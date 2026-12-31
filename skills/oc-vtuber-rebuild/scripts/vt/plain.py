"""Clean paint for skin: one closed shape, one even colour with a soft rim, one even outline. And the shadow that a lock throws on it.

A picture has its shadows, smears of the features and half an outline drawn into the skin. A part that other parts move over needs none of
that: whatever is painted into it stays behind when the hair, the eyes or the head above it move, and shows as a blotch.

"cut": {..., "plain": {                       on a part that is cut from the picture, or alone with "shape" (then nothing is cut)
    "shape": [[x, y], ...],                   closed curve; without it the outline of the cut part, smoothed by "smooth" px
    "like": "Neck",                           same box as this part (a shadow that rides on it)
    "color": "#fbdcdc",                       default: the middle colour of the clean paint of the cut part
    "rim": ["#f6c3c4", 5],                    colour at the edge and how far it reaches inwards
    "line": ["ink", 1.9],                     outline, colour and width; null: none
    "open": [[x0, y0, x1, y1], ...],          boxes without outline (where the part goes on below another one)
    "keep": [[[x, y], ...], ...],             areas whose drawn paint stays (collar bones), soft border
    "edge": 0.3,                              softness of the border in px
    "tone": 0.35}}                            share of the drawn light and shade that stays, very soft (sigma 14 px)
"""
import math
import numpy as np
import cv2


def curve(m, k, smooth, corner=48.):
    """outline of the largest piece of a mask as a smooth closed curve in px; corners stay"""
    from scipy.ndimage import gaussian_filter1d
    c = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0].astype(float)
    d = np.linalg.norm(np.roll(c, -1, 0) - c, axis=1)
    s = np.concatenate([[0], np.cumsum(d)])
    n = int(s[-1] / k * 4)                                          # a point every quarter px
    c = np.stack([np.interp(np.arange(n) / n * s[-1], s, np.append(c[:, i], c[0, i])) for i in (0, 1)], 1) / k
    a = gaussian_filter1d(c, 6., axis=0, mode='wrap')
    u, v = a - np.roll(a, 14, 0), np.roll(a, -14, 0) - a
    t = np.degrees(np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1))))
    w = np.clip((t - corner) / 15, 0, 1)                            # at a corner (chin) little smoothing
    w = gaussian_filter1d(w, 6., mode='wrap')
    w = np.clip(w / max(w.max(), 1e-6), 0, 1) if w.max() > .2 else w
    b = gaussian_filter1d(c, smooth * 4, axis=0, mode='wrap')
    return b * (1 - w[:, None]) + gaussian_filter1d(c, 3., axis=0, mode='wrap') * w[:, None]


def fill(q, shape, k, off, soft=.3):
    """soft-edged mask of a dense closed curve, and its distance to the edge in px (positive inside)"""
    s = 2
    m = np.zeros((shape[0] * s, shape[1] * s), np.uint8)
    cv2.fillPoly(m, [np.round((q - off) * k * s * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    i = np.pad(m > .5, 1).astype(np.uint8)
    d = (cv2.distanceTransform(i, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - i, cv2.DIST_L2, 5))[1:-1, 1:-1] / k
    return np.clip(cv2.GaussianBlur(m, (0, 0), max(soft * k, .3)), 0, 1), d


def blurred(rgb, m, s):
    """mean of the colours where m holds, over a wide neighbourhood"""
    f = 4
    h, w = m.shape
    a = np.dstack([rgb * m[..., None], m]).astype(np.float32)
    a = cv2.resize(a, (max(w // f, 1), max(h // f, 1)), interpolation=cv2.INTER_AREA)
    a = cv2.GaussianBlur(a, (0, 0), s / f, borderType=cv2.BORDER_REPLICATE)
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC)
    return a[..., :3] / np.maximum(a[..., 3:], 1e-4), a[..., 3]


def skin(oc, n, p, have=None):
    """clean paint of part n. p: the part as it was cut (None: only the numbers in its "plain" entry)"""
    from .cut import color, resolve, smooth_curve, raster, many
    from .parts import crop
    c, k = resolve(oc, n), oc.texels
    o = c['plain'] if isinstance(c['plain'], dict) else {}
    like = o.get('like')
    if like and like not in (have or {}):
        like = next((q for q in (have or {}) if q == f'{o["like"]}.{n.partition(".")[2]}'), None)
        if like is None:
            return p
    if o.get('shape'):
        q = smooth_curve(o['shape'], True, .25)
    elif p is not None:
        q = curve(p['img'][..., 3] > .5, k, float(o.get('smooth', 2.5))) + [p['ox'] + .5 / k, p['oy'] + .5 / k]
    else:
        raise ValueError(f'{n}: "plain" needs a "shape" when nothing is cut')
    if like:
        r = have[like]
        off, size = np.array([r['ox'], r['oy']]), r['img'].shape[:2]
    else:
        lo, hi = np.floor(q.min(0)) - 4, np.ceil(q.max(0)) + 4
        off, size = lo, (int((hi - lo)[1] * k), int((hi - lo)[0] * k))
    a, d = fill(q, size, k, off, float(o.get('edge', .22)))
    src = None
    if p is not None:                                               # the drawn paint in this frame
        x, y = [int(round(v * k)) for v in (np.array([p['ox'], p['oy']]) - off)]
        src = np.zeros(size + (4,), np.float32)
        h, w = p['img'].shape[:2]
        u0, v0, u1, v1 = max(0, -x), max(0, -y), min(w, size[1] - x), min(h, size[0] - y)
        src[y + v0:y + v1, x + u0:x + u1] = p['img'][v0:v1, u0:u1]
    good = None
    if src is not None:
        L = src[..., :3].sum(-1)
        m = (src[..., 3] > .98) & (d > 6)
        t = color(o['color'], oc) if o.get('color') else np.median(src[..., :3][m], 0) if m.any() else np.ones(3) * .9
        good = m & (np.abs(src[..., :3] - t).max(-1) < .07)
    col = color(o['color'], oc) if o.get('color') else np.median(src[..., :3][good], 0)
    f = np.broadcast_to(col, size + (3,)).astype(np.float32).copy()
    if good is not None and o.get('tone', .35) and good.sum() > 400:
        b, v = blurred(src[..., :3], good.astype(np.float32), 14 * k)
        w = float(o.get('tone', .35)) * np.clip(v / .3, 0, 1)[..., None]
        f = f + (b - np.median(b[good], 0)).clip(-.05, .05) * w
    if o.get('rim'):
        w = np.clip(1 - np.maximum(d, 0) / float(o['rim'][1]), 0, 1)
        w = (w * w * (3 - 2 * w))[..., None]
        f = f * (1 - w) + color(o['rim'][0], oc) * w
    if o.get('keep') and src is not None:
        w = cv2.GaussianBlur(np.maximum.reduce([raster([l], size, k, False, off) for l in many(o['keep'])]), (0, 0), 1.6 * k)
        w = (np.clip(2 * w - .5, 0, 1) * (src[..., 3] > .98))[..., None]
        f = f * (1 - w) + src[..., :3] * w
    if o.get('line', True):
        l = o['line'] if isinstance(o.get('line'), list) else ['ink', float(oc.c.get('line', 1.5)) * 1.25]
        w = np.clip((float(l[1]) - d) * k / 1.6 + .5, 0, 1)
        for x0, y0, x1, y1 in o.get('open', []):
            X, Y = (np.arange(size[1]) + .5) / k + off[0], (np.arange(size[0]) + .5) / k + off[1]
            w = w * (1 - np.clip(np.minimum(X - x0, x1 - X) / 1.5 + .5, 0, 1)[None] * np.clip(np.minimum(Y - y0, y1 - Y) / 1.5 + .5, 0, 1)[:, None])
        f = f * (1 - w[..., None]) + color(l[0], oc) * w[..., None]
    a = a * float(o.get('alpha', 1.))
    img = np.dstack([f.clip(0, 1), a]).astype(np.float32)
    if like:
        r = {'img': img, 'ox': have[like]['ox'], 'oy': have[like]['oy'], 'res': k}
    else:
        r = crop(img, off[0], off[1], k)
    for q in ('root', 'tip', 'soft'):
        if p is not None and p.get(q) is not None:
            r[q] = p[q]
    return r


def slat(C, n):
    """one pleat of a skirt as a complete stiff piece. "cut": {"slat": {"left": [[x, y], ...], "right": [[x, y], ...], "hem": [[x, y], ...], "lap": [8, 14]}}:
    line of the neighbour at the left, own line at the right, lower edge (outside of its line), and how far the slat goes on below the left neighbour,
    at the belt and at the hem. "first": true: the left line is its own outline, nothing lies over it. The upper edge goes on below the belt
    ("lower": {"waist": [[x, y], ...]} of the character = lower edge of the belt, "tuck": px). Order of the parts: a slat lies over its right neighbour"""
    from .cut import resolve, color, smooth_curve
    from .parts import crop
    from scipy import ndimage as nd
    oc, k = C.oc, C.k
    o, low = resolve(oc, n)['slat'], oc.c['lower']
    W, tuck = np.asarray(low['waist'], float), float(low.get('tuck', 12))
    l, r, m = [np.asarray(o[q], float) for q in ('left', 'right', 'hem')]
    lap = [0., 0.] if o.get('first') else o.get('lap', [8, 14])
    x0, x1 = min(l[:, 0].min(), r[:, 0].min()) - max(lap) - 3, max(r[:, 0].max(), l[:, 0].max()) + 3
    y0, y1 = min(l[0, 1], r[0, 1], W[:, 1].min()) - tuck - 3, m[:, 1].max() + 6
    a, b = [int(np.floor((v - q) * k)) for v, q in zip((x0, y0), C.o)]
    w, h = int((x1 - x0) * k), int((y1 - y0) * k)
    Y, X = np.mgrid[:h, :w].astype(np.float32)
    X, Y = (X + a + .5) / k + C.o[0], (Y + b + .5) / k + C.o[1]

    def side(p, y):                                                 # x of an edge at height y, straight on beyond its ends
        q = smooth_curve(p, False, .5) if len(p) > 2 else p
        x = np.interp(y, q[:, 1], q[:, 0])
        s0, s1 = [(e[1][0] - e[0][0]) / (e[1][1] - e[0][1]) for e in ((p[0], p[1]), (p[-2], p[-1]))]
        return np.where(y < q[0, 1], q[0, 0] + s0 * (y - q[0, 1]), np.where(y > q[-1, 1], q[-1, 0] + s1 * (y - q[-1, 1]), x))

    def level(p, x):                                                # y of an edge at x
        s0, s1 = [(e[1][1] - e[0][1]) / (e[1][0] - e[0][0]) for e in ((p[0], p[1]), (p[-2], p[-1]))]
        return np.where(x < p[0, 0], p[0, 1] + s0 * (x - p[0, 0]), np.where(x > p[-1, 0], p[-1, 1] + s1 * (x - p[-1, 0]), np.interp(x, p[:, 0], p[:, 1])))
    L, R, H, T = side(l, Y), side(r, Y), level(m, X), level(W, X)
    ln = float(o.get('line', 1.9)) / 2
    f = np.clip((Y - T) / np.maximum(H - T, 1), 0, 1)
    out = L - (ln if o.get('first') else lap[0] + (lap[1] - lap[0]) * f)
    slope = lambda p: math.hypot(1, (p[-1, 0] - p[0, 0]) / (p[-1, 1] - p[0, 1]))
    d = np.minimum(np.minimum((X - out) / slope(l), (R + ln - X) / slope(r)), np.minimum(H - Y, Y - (T - tuck)))
    al = np.clip(d * k + .5, 0, 1)
    seen = (X > (L - ln + .5 if o.get('first') else L + ln + .3)) & (X < R + ln - .45) & (Y > T + .9) & (Y < H - .4)
    rgb = np.zeros((h, w, 3), np.float32)
    P = C.a[max(b, 0):b + h, max(a, 0):a + w, :3]
    rgb[max(-b, 0):max(-b, 0) + P.shape[0], max(-a, 0):max(-a, 0) + P.shape[1]] = P
    j = nd.distance_transform_edt(~seen, return_distances=False, return_indices=True)
    c = rgb[j[0], j[1]]
    if not o.get('first'):                                          # the return of the fold: in the shade of the neighbour, with the hem going on
        hid = np.clip((L + ln + .3 - X) * k / 2 + .5, 0, 1)[..., None]
        ink, sh = color('ink', oc), color(o.get('shade', low.get('shade', '#2b1a35')))
        hem = np.clip((1.5 - (H - Y)) * k + .5, 0, 1)[..., None]
        c = c * (1 - hid) + (sh * (1 - hem) + ink * hem) * hid
    img = np.dstack([c, al]).astype(np.float32)
    p = crop(img, a / k + C.o[0], b / k + C.o[1], k)
    p['root'], p['tip'] = np.array([(l[0, 0] + r[0, 0]) / 2, float(level(W, (l[0, 0] + r[0, 0]) / 2))]), m.mean(0)
    return p


def repeat(C, n):
    """a band with a repeating pattern (zip, chain, stitches) as one complete strip, also where something hangs in front of it.
    "cut": {"repeat": {"line": [[x, y], ...], "width": 12, "from": [a, b], "period": 5.2, "end": 8}}: middle line from end to end, whole width with its
    outline, the clean stretch of it that is seen (px along the line), length of one repeat (measured when left out), length at the end that is
    kept as drawn (a stop)"""
    from .cut import resolve, smooth_curve
    from .parts import crop
    oc, k = C.oc, C.k
    o = resolve(oc, n)['repeat']
    q = smooth_curve(o['line'], False, .05) if len(o['line']) > 2 else np.linspace(o['line'][0], o['line'][1], 4000)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    m = int(s[-1] * k)
    u = (np.arange(m) + .5) / k
    c = np.stack([np.interp(u, s, q[:, i]) for i in (0, 1)], 1)
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    w = int(round(o['width'] * k))
    v = (np.arange(w) + .5) / k - o['width'] / 2
    P = c[:, None] + np.stack([-t[:, 1], t[:, 0]], 1)[:, None] * -v[None, :, None]            # along, across (to the right of the way for a line that runs down)
    g = ((P - C.o) * k - .5).astype(np.float32)
    S_ = cv2.remap(C.a[..., :3], g[..., 0], g[..., 1], cv2.INTER_LINEAR)                       # the strip as drawn
    a, b = [int(x * k) for x in o['from']]
    Z = S_[a:b]
    if o.get('period'):
        p = o['period'] * k
    else:
        e = (Z - Z.mean(0)).reshape(len(Z), -1)
        r = np.array([(e[:-i] * e[i:]).mean() for i in range(int(2 * k), int(14 * k))])
        i = next((i for i in range(1, len(r) - 1) if r[i] > r[i - 1] and r[i] >= r[i + 1] and r[i] > .3 * (e * e).mean()), int(r.argmax()))
        p, best = i + int(2 * k), -1                                # then finer: over many repeats
        for f in np.arange(p * .94, p * 1.06, .02):
            j = ((np.arange(len(Z)) / f % 1) * 24).astype(int)
            T = np.stack([Z[j == q_].mean(0) for q_ in range(24)])
            y = ((T - T.mean(0)) ** 2).mean()
            if y > best:
                best, p = y, f
        print(f'{n}: one repeat is {p / k:.2f} px')
    N = max(8, int(round(p)))
    ph = (np.arange(a, b) / p % 1) * N
    T = np.stack([np.median(Z[np.minimum(np.abs(ph - q_ - .5), N - np.abs(ph - q_ - .5)) < .8], 0) for q_ in range(N)])
    ph = ((np.arange(m) + .5) / p % 1) * N - .5
    i, f = np.floor(ph).astype(int), (ph - np.floor(ph))[:, None, None]
    R = T[i % N] * (1 - f) + T[(i + 1) % N] * f
    e = int(float(o.get('end', 0)) * k)
    if e:
        h = np.clip((np.arange(m) - (m - e)) / 2 + .5, 0, 1)[:, None, None]
        R = R * (1 - h) + S_ * h
    lo, hi = np.floor(P.reshape(-1, 2).min(0)) - 3, np.ceil(P.reshape(-1, 2).max(0)) + 3
    x, y = np.meshgrid((np.arange(int((hi[0] - lo[0]) * k)) + .5) / k + lo[0], (np.arange(int((hi[1] - lo[1]) * k)) + .5) / k + lo[1])
    from scipy.spatial import cKDTree
    d, j = cKDTree(c).query(np.stack([x.ravel(), y.ravel()], 1))
    z = np.stack([x.ravel(), y.ravel()], 1) - c[j]
    V = -(z * np.stack([-t[j, 1], t[j, 0]], 1)).sum(1)
    U = j / k + (z * t[j]).sum(1)
    al = np.clip((o['width'] / 2 - np.abs(V)) * k + .5, 0, 1) * np.clip(U * k + .5, 0, 1) * np.clip((m / k - U) * k + .5, 0, 1)
    col = cv2.remap(R.astype(np.float32), ((V + o['width'] / 2) * k - .5).astype(np.float32).reshape(x.shape), (U * k - .5).astype(np.float32).reshape(x.shape), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return crop(np.dstack([col, al.reshape(x.shape)]).astype(np.float32), lo[0], lo[1], k)


# ---------------------------------------------------------------------------------------------------- shadows of single locks
def names(oc):
    """lock -> name of its shadow"""
    from .config import base, side
    return {n: base(n) + 'Cast' + ('.' + side(n) if side(n) else '') for n in oc.casts}


def casts(oc, P):
    """shadows of the locks in front of the face, made from the locks themselves: same mesh, same numbers, so they can never come apart. The
    lock and its shadow get one common, slightly larger box"""
    from .cut import color, grow
    o = oc.c.get('casts') or {}
    for n, m in names(oc).items():
        if n not in P:
            continue
        p, k = P[n], P[n].get('res', oc.texels)
        dx, dy = o.get('shift', [0., 3.5])
        g = float(o.get('grow', .8))
        e = int(np.ceil(max(abs(dx), abs(dy)) + g + 1.5))
        a = np.asarray(p['img'], np.float32)
        a = a / 255 if a.max() > 1.5 else a
        h, w = a.shape[:2]
        V = p.get('V') or list(oc.mesh(n, w / k, h / k))
        b = np.pad(a, ((e * k, e * k), (e * k, e * k), (0, 0)))
        b[..., :3] = np.pad(a[..., :3], ((e * k, e * k), (e * k, e * k), (0, 0)), mode='edge')
        p = {**p, 'img': b, 'ox': p['ox'] - e, 'oy': p['oy'] - e, 'V': V, 'res': k}
        if p.get('hid') is not None:
            p['hid'] = np.pad(p['hid'], e * k)
        s = grow(np.pad(a[..., 3] > .5, e * k), g * k).astype(np.float32)
        s = cv2.warpAffine(s, np.float32([[1, 0, dx * k], [0, 1, dy * k]]), (b.shape[1], b.shape[0]))
        s = cv2.GaussianBlur(s, (0, 0), float(o.get('edge', .35)) * k)
        P[n] = p
        P[m] = {**{q: v for q, v in p.items() if q not in ('hid', 'finished', 'layer')}, 'img': np.dstack([np.broadcast_to(color(o.get('color', '#f5a9ae'), oc), b.shape[:2] + (3,)), s]).astype(np.float32)}
    return P


def mend(p, items):
    """cloth painted as if the thing that hangs over it was not there. A tag, a buckle or a brooch leaves a ring in the paint behind it (its shadow,
    its outline, seams that stop), and that ring stays in place when the thing swings. "mend": [{"area": outline round the thing with its shadow,
    "like": [y0, y1]}]: inside the area the folds and seams of the rows y0..y1 go on up or down, on the light of the paint round the area"""
    from .cut import push_pull, raster, grow
    a, k = np.asarray(p['img'], np.float32), p['res']
    a = a.copy()
    for q in items:
        m = raster([q['area']], a.shape[:2], k, False, (p['ox'], p['oy']))
        ok = a[..., 3] > .5
        y0, y1 = [int(np.clip(round((v - p['oy']) * k), 0, a.shape[0])) for v in q['like']]
        blur = lambda z, s: cv2.GaussianBlur(z, (0, 0), s * k)
        soft = float(q.get('soft', 4))
        low = blur(push_pull(a[..., :3], ok & (m < .02)), soft)
        row, w = a[y0:y1, :, :3] * ok[y0:y1, :, None], ok[y0:y1].sum(0)
        row = row.sum(0) / np.maximum(w, 1)[:, None]
        have = w > .5 * (y1 - y0)
        x = np.arange(a.shape[1])
        if have.sum() < 4:
            continue
        row = np.stack([np.interp(x, x[have], row[have, c]) for c in range(3)], 1).astype(np.float32)
        fine = row - cv2.GaussianBlur(row[None], (0, 0), soft * k, borderType=cv2.BORDER_REPLICATE)[0]
        new = np.clip(low + fine[None], 0, 1)
        s = np.clip(blur(m, .8), 0, 1)[..., None]
        a[..., :3] = a[..., :3] * (1 - s) + new * s
    return {**p, 'img': a}


def noise(x, seed, step):
    """smooth random values -1..1 along x, about one bend per `step`"""
    g = np.random.default_rng(seed).uniform(-1, 1, int(np.ceil(np.ptp(x) / step)) + 4).astype(np.float32)
    v = (x - x.min()) / step + 1
    i = np.floor(v).astype(int)
    f = v - i
    f = f * f * (3 - 2 * f)
    return g[i] * (1 - f) + g[i + 1] * f


def melt(p, line, n):
    """a lock of the back hair comes out of the mass below it without an outline: opacity grows over the first n px of its line ("melt": n). Otherwise its
    round beginning shows as a lump as soon as the locks in front swing or turn away"""
    from scipy.spatial import cKDTree
    from .cut import smooth_curve
    l = smooth_curve(np.asarray(line, float), False, .5)[:, :2]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))])
    H, W = p['img'].shape[:2]
    y, x = np.mgrid[:H, :W]
    k = p['res'] if 'res' in p else 4
    q = s[cKDTree(l).query(np.stack([(x.ravel() + .5) / k + p['ox'], (y.ravel() + .5) / k + p['oy']], 1))[1]].reshape(H, W)
    a = np.clip((q - .1 * n) / (.9 * n), 0, 1)
    img = p['img'].copy()
    img[..., 3] *= (a * a * (3 - 2 * a)).astype(np.float32)
    return {**p, 'img': img}


def gentle(oc, p, line, o, done):
    """a lock painted like the hair behind it instead of a cel: "gentle": {"line": 1.2, "root": .3, "blur": 2.5, "detail": .35, "rim": .16, "tone": ["HairSide", .5]}
    line: width of the outline at the tip, root: share of it that is left at the root, where the line also turns from ink to the dark tone of the hair;
    blur, detail: the paint is smoothed over so many px, this share of the old detail stays; rim: a little darker towards both edges;
    tone: part whose median colour (or a colour "#rrggbb") is approached, and how far. A lock with a full black line on both sides from root to tip, hard dark bands and
    flat paint reads as a sticker beside soft hair, above all where several lie side by side"""
    from scipy.spatial import cKDTree
    from scipy import ndimage as nd
    from .cut import smooth_curve, nearest, color
    k = p['res'] if 'res' in p else 4
    img = p['img'].copy()
    rgb, al = img[..., :3], img[..., 3]
    H, W = al.shape
    l = smooth_curve(np.asarray(line, float), False, .5)[:, :2]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))])
    y, x = np.mgrid[:H, :W]
    t = (s[cKDTree(l).query(np.stack([(x.ravel() + .5) / k + p['ox'], (y.ravel() + .5) / k + p['oy']], 1))[1]] / s[-1]).reshape(H, W).astype(np.float32)
    t = cv2.GaussianBlur(t, (0, 0), 1.5 * k)
    on = al > .5 if (al > .5).any() else al > 0
    full = nd.binary_fill_holes(al > .04)                           # a root that fades out is no edge
    d = np.where(on, cv2.distanceTransform(np.pad(on.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1], 0) / k
    d = np.maximum(d, cv2.distanceTransform(np.pad(full.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1] / k - .25)
    dark = (rgb.max(2) < .46) & (d < 4.5)
    dark = cv2.dilate(dark.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
    paint = on & ~dark & (d > 1.)
    if paint.sum() < 20 * k * k:                                    # a lock so thin that nothing but line is left: the lighter half of it
        paint = on & (rgb.max(2) >= np.quantile(rgb.max(2)[on], .6))
    f = nearest(rgb, paint)                                         # paint without lines, carried on to the edge
    g = float(o.get('blur', 2.5)) * k
    m = full.astype(np.float32)
    b = cv2.GaussianBlur(f * m[..., None], (0, 0), g) / np.maximum(cv2.GaussianBlur(m, (0, 0), g), 1e-3)[..., None]
    c = b + float(o.get('detail', .35)) * (cv2.GaussianBlur(f, (0, 0), .5 * k) - b)
    c = np.where(full[..., None], c, f)
    q = o.get('tone')
    if q and (str(q[0]).startswith('#') or done.get(q[0]) is not None):
        if str(q[0]).startswith('#'):
            r = color(q[0], oc)
        else:
            r = done[q[0]]['img']
            r = np.median(r[..., :3][(r[..., 3] > .95) & (r[..., :3].max(2) > .4)], 0)
        c = c * (1 + float(q[1]) * (r / np.maximum(np.median(c[on], 0), 1e-3) - 1))
    c = c * (1 - float(o.get('rim', .16)) * np.exp(-(d / 2.6) ** 2))[..., None]
    a = np.clip((t - .12) / .55, 0, 1)
    a = a * a * (3 - 2 * a)
    w = float(o.get('line', 1.2)) * (float(o.get('root', .3)) + (1 - float(o.get('root', .3))) * a)
    ink = color('ink', oc)
    deep = np.median(c[on], 0) * .36                                # the line near the root: dark tone of the hair itself
    z = np.clip((w - d) * k * .55 + .5, 0, 1) * (.55 + .45 * a)
    e = deep + (ink - deep) * (a * .85)[..., None]
    c = c + (e - c) * z[..., None]
    img[..., :3] = np.clip(c, 0, 1)
    return {**p, 'img': img.astype(np.float32)}


def strip(oc, face, k):
    """ink for the outline of the turned face: a straight 2 px wide strip as high as the face; the rig lays it along the outermost points.
    "strip": "Face" (base part), role faceline, a mesh with as many rows as the face"""
    from .cut import color
    if face is None:
        return None
    H, W = face['img'].shape[0], 2 * k
    w = float(oc.c.get('line', 1.5))
    x = (np.arange(W) + .5) / k
    a = np.clip((x - (1.75 - w)) * k * .5 + .5, 0, 1) * np.clip((1.75 - x) * k * .7 + .5, 0, 1)      # inner edge, outer edge: the outline sits at 1.75
    q = face['img']                                                 # ink as the drawn outline of the face has it
    m = cv2.distanceTransform(np.pad((q[..., 3] > .5).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    e = q[..., :3][(m > .3 * k) & (m < w * k)]
    u = e @ np.array([.3, .59, .11], np.float32)
    ink = np.median(e[u <= np.quantile(u, .2)], 0) if len(e) > 50 else color('ink', oc)
    y = np.minimum(np.arange(H), H - 1 - np.arange(H)) / k          # both ends run out softly
    a = a[None] * np.clip((y - .5) / 3, 0, 1)[:, None]
    img = np.dstack([np.broadcast_to(np.asarray(ink, np.float32), (H, W, 3)), a.astype(np.float32)]).astype(np.float32)
    return dict(img=img, ox=face['ox'] + face['img'].shape[1] / k / 2 - 1, oy=face['oy'], res=k)


def tuft(oc, q, look, k, st=None):
    """back hair as a bundle of complete locks. Whatever lies behind the front locks comes into sight when they swing; it has to be finished hair then:
    broad locks that begin in one mass and end in one curved point each, clean outline, darker than the front, no shine.
    "tuft": {"mass": [[x, y], ...] closed shape the locks grow from (or null), "locks": [[[[x, y], ... root to tip], width], ...] from back to front,
    "root": light at the roots, "tip": light at the tips, "open": [[x0, y0, x1, y1], ...] where the outline is left out}. st: "strands" for the mass"""
    from scipy.spatial import cKDTree
    from .cut import smooth_curve, color
    L = [(smooth_curve(l, False, .5)[:, :2], float(w)) for l, w in q['locks']]
    X = np.concatenate([l for l, _ in L] + ([np.asarray(q['mass'], float)] if q.get('mass') else []))
    m = max([w for _, w in L] + [4.]) / 2 + 3
    off, hi = np.floor(X.min(0) - m), np.ceil(X.max(0) + m)
    W, H = [int(v * k) for v in hi - off]
    lum = look @ np.array([.3, .59, .11], np.float32)
    o = np.argsort(lum)
    dark, mid = [np.median(look[o[int(a * len(o)):int(b * len(o))]], 0) for a, b in ((.02, .10), (.45, .65))]
    ink, r, e, seed = color('ink', oc), float(q.get('root', .12)), float(q.get('tip', .75)), int(q.get('seed', 1))
    mix = lambda a, b, t: a * (1 - t[..., None]) + b * t[..., None]
    ease = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
    def mask(p):
        z = np.zeros((2 * H, 2 * W), np.uint8)
        cv2.fillPoly(z, [np.round((p - off) * k * 32).astype(np.int32)], 255, cv2.LINE_AA, 4)
        return cv2.resize(z, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    U = mask(smooth_curve(q['mass'], True, .5)) if q.get('mass') else np.zeros((H, W), np.float32)
    rgb = np.broadcast_to(dark * (1 - r) + mid * r, (H, W, 3)).astype(np.float32).copy()
    if st:
        rgb = strands({'img': np.dstack([rgb, np.ones((H, W), np.float32)]), 'ox': off[0], 'oy': off[1], 'res': k}, st, look)['img'][..., :3]
    for j, (l, w) in enumerate(L):
        g = np.gradient(l, axis=0)
        g /= np.maximum(np.linalg.norm(g, axis=1), 1e-6)[:, None]
        N, t = np.stack([-g[:, 1], g[:, 0]], 1), np.linspace(0, 1, len(l))
        h = w / 2 * (.8 + .2 * ease(t / .3)) * (1 - np.clip((t - .3) / .7, 0, 1) ** 1.7)
        M = mask(np.concatenate([l + N * h[:, None], (l - N * h[:, None])[::-1]]))
        y, x = np.nonzero(M > 0)
        if not len(x):
            continue
        P = np.stack([x + .5, y + .5], 1) / k + off
        i = cKDTree(l).query(P)[1]
        d = ((P - l[i]) * N[i]).sum(1)
        s, T = np.clip(d / np.maximum(h[i], .3), -1, 1), t[i]
        u = s * w / 9 + .5 * noise(T * 3, seed + 7 * j, 1.)
        light = r + (e - r) * ease(T * 1.15) + .13 * noise(u, seed + 31 * j, .5) + .08 * (1 - s * s) - .05
        c = np.clip(1.35 - (1 - np.abs(s)) * h[i] / .95, 0, 1) * ease((T - .1) / .3)
        col = mix(mix(dark, mid, np.clip(light, 0, 1)), .35 * dark + .65 * ink, .9 * c)
        b = M[y, x] * ease(T / .16)
        rgb[y, x] = mix(rgb[y, x], col, b)
        U = np.maximum(U, M)
    f = np.pad(U > .5, 1).astype(np.uint8)
    d = cv2.distanceTransform(f, cv2.DIST_L2, 5)[1:-1, 1:-1] / k
    w = np.clip((float(q.get('line', 1.4)) - d) * k / 1.6 + .5, 0, 1)
    xx, yy = (np.arange(W) + .5) / k + off[0], (np.arange(H) + .5) / k + off[1]
    for x0, y0, x1, y1 in q.get('open', []):
        w = w * (1 - np.clip(np.minimum(xx - x0, x1 - xx) / 1.5 + .5, 0, 1)[None] * np.clip(np.minimum(yy - y0, y1 - yy) / 1.5 + .5, 0, 1)[:, None])
    return {'img': np.dstack([mix(rgb, ink, w), U]).clip(0, 1).astype(np.float32), 'ox': float(off[0]), 'oy': float(off[1]), 'res': k}


def strands(p, q, look, drawn=None):
    """a mass of hair as strands in the shade. What lies behind the front locks is not drawn in any picture, and a smooth fill there looks like a hole.
    "strands": {"lines": [[root ... tip], ...] side by side, "width": px of a strand, "root": light at the roots, "tip": light at the tips, "keep":
    how far (px) drawn paint reaches}. look: (n, 3) paint of the hair of this character, drawn: mask of paint that stays"""
    from scipy.interpolate import RBFInterpolator
    from .cut import smooth_curve
    a, k = np.asarray(p['img'], np.float32).copy(), p['res']
    h, w = a.shape[:2]
    X, V = [], []
    for i, l in enumerate(q['lines']):
        c = smooth_curve(l, False, 4.)[:, :2]
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
        X.append(c), V.append(np.stack([np.full(len(c), float(i)), d / d[-1]], 1))
    X, V = np.concatenate(X), np.concatenate(V)
    s = 4.
    gx, gy = np.arange(0, w / k + s, s), np.arange(0, h / k + s, s)
    G = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2) + [p['ox'], p['oy']]
    F = RBFInterpolator(X, V, kernel='linear', smoothing=1.)(G).reshape(len(gy), len(gx), 2).astype(np.float32)
    x, y = np.meshgrid((np.arange(w) + .5) / k / s, (np.arange(h) + .5) / k / s)
    F = cv2.remap(cv2.GaussianBlur(F, (0, 0), 1.2), x.astype(np.float32), y.astype(np.float32), cv2.INTER_CUBIC)
    c, t = F[..., 0], np.clip(F[..., 1], 0, 1)
    gap = np.median([np.linalg.norm(np.asarray(m, float)[len(m) // 2] - np.asarray(l, float)[len(l) // 2]) for l, m in zip(q['lines'], q['lines'][1:])])
    u = c * float(gap) / float(q.get('width', 7))                   # strands across
    lum = look @ np.array([.3, .59, .11], np.float32)
    o = np.argsort(lum)
    dark, mid = np.median(look[o[int(.02 * len(o)):int(.10 * len(o))]], 0), np.median(look[o[int(.45 * len(o)):int(.65 * len(o))]], 0)
    seed = int(q.get('seed', 1))
    r, e = float(q.get('root', .45)), float(q.get('tip', .85))
    z = np.clip(t * 1.25, 0, 1)
    light = r + (e - r) * z * z * (3 - 2 * z) + .22 * noise(u, seed, 1.) + .10 * noise(u, seed + 1, .37)
    b = u + .25 * noise(t * 6 + .13 * u, seed + 2, 1.)
    f = np.abs(b - np.round(b)) * float(q.get('width', 7))           # px from the crease between two strands
    j = np.round(b).astype(int)
    deep = np.random.default_rng(seed + 3).uniform(.25, .95, int(np.ptp(j)) + 2)[j - j.min()]
    crease = np.clip(1.5 - f / (.45 + .5 * t), 0, 1) * deep * np.clip(1.15 - np.abs(t - .6) * 1.3, .2, 1)
    light = np.clip(light - .6 * crease, 0, 1.1)[..., None]
    paint = (dark * (1 - light) + mid * light).clip(0, 1).astype(np.float32)
    if drawn is None:
        m = np.ones((h, w, 1), np.float32)
    else:
        m = 1 - np.clip(cv2.GaussianBlur(drawn.astype(np.float32), (0, 0), float(q.get('keep', 2)) * k) * 2 - 1, 0, 1)[..., None]
    rim = cv2.distanceTransform(np.pad(a[..., 3] > .5, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] / k
    ink = np.clip(2.6 - rim, 0, 1)[..., None] * (a[..., :3] @ np.array([.3, .59, .11], np.float32) < .16)[..., None]      # its outline stays
    a[..., :3] = a[..., :3] * (1 - m * (1 - ink)) + paint * m * (1 - ink)
    return {**p, 'img': a}
