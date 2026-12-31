"""What a face needs beside plain cutting: outline below the hair, the layers of the eye, the closed lash, blush and glowing eyes (the mouth: mouth.py).

oc.json:
  "eyes":  {"l": {"open":  closed curve along the edge of the eye opening (lower edge of the upper lash, upper edge of the lower lash),
                  "iris":  [centre x, centre y, half width, half height] of the whole iris, hidden part included,
                  "shine": [closed curve, ...] around each highlight,
                  "lash":  closed curve(s) around the upper lash with wing and spikes,
                  "low":   closed curve(s) around the lower lash,
                  "crease": [[x, y, width], ...] or a list along the lid line,
                  "seen":  strokes on the visible part of the eye, only needed when hair covers the opening,
                  "fit": false   the ellipse of the iris is taken as given (default: moved onto the dark rim, at most a few px),
                  "close": {"bow": 1, "down": 0}  line the lid closes on: curve against the template's (0 straight, -1 the other way round), px lower,
                  "shut":  [[[x, y, width], ...], ...] brush lines of the closed lash (default: from the template; only for the role lashshut),
                  "exact": true: "lash", "low" and "crease" are exact outlines (closed curves, or brush lines [x, y, width]) read from the
                           picture at 20x; the layers become complete clean shapes. Without it they are lifted off by their difference},
            "r": the same in its own coordinates; left out = mirror image of "l"}"""
import copy, math
import numpy as np
import cv2
from .config import side

# half width of the face in units per height V (0 eye line, 1 chin, above the eyes in units), from a measured rig
HALF = [(-1.46, .30), (-1.4, .43), (-1.3, .585), (-1.2, .70), (-1.1, .78), (-1.0, .86), (-.9, .935), (-.8, 1.0), (-.7, 1.035), (-.6, 1.055), (-.5, 1.062), (-.4, 1.06), (-.3, 1.05), (-.2, 1.03),
        (-.1, 1.0), (0., .962), (.1, .905), (.2, .845), (.3, .79), (.4, .74), (.5, .687), (.6, .63), (.7, .543), (.8, .418), (.9, .25), (.96, .13), (1., .035)]
SIDES = dict(l=-1, r=1)


# ---------------------------------------------------------------------------------------------------- outline of the face
def face_shape(C, n):
    """template outline fitted to the part of the jaw that is not covered by hair -> closed curve in canonical px"""
    oc, k = C.oc, C.k
    i, V = C.rank[n] + 1, np.array(HALF)
    e, c, u = oc.marks['eye'], oc.marks['chin'], oc.unit
    y_of = lambda v: np.where(v > 0, e + v * (c - e), e + v * u)
    fit = {-1: [], 1: []}
    for v in np.arange(.3, .985, .015):
        j = int((y_of(v) - C.o[1]) * k)
        if not 0 <= j < C.H:
            continue
        x = np.nonzero(C.lab[j] == i)[0]
        if len(x) < 8 * k:
            continue
        for s, q in ((-1, x[0]), (1, x[-1])):
            out = C.lab[j][np.clip(np.arange(q + s, q + s * 2 * k, s), 0, C.W - 1)]
            if (out < i).mean() > .8:                                # beside the jaw lies something behind the face: the edge is real
                h = s * ((q + .5) / k + C.o[0] - oc.cx) / u
                fit[s].append((v, h / np.interp(v, V[:, 0], V[:, 1])))
    o = {}
    for s in (-1, 1):
        r = np.array(fit[s] or fit[-s] or [(1., 1.)])
        r = r[np.argsort(r[:, 0])]
        if len(r) > 6:
            q = np.pad(r[:, 1], 2, mode='edge')
            r[:, 1] = np.median(np.stack([q[a:a + len(r)] for a in range(5)]), 0)
        v0, r0 = r[0]
        vs = np.concatenate([V[V[:, 0] < v0 - .02, 0], np.arange(v0, .99, .04), [1.]])
        ra = np.where(vs < v0, 1 + (r0 - 1) * np.clip(1 - (v0 - vs) / .7, 0, 1), np.interp(vs, r[:, 0], r[:, 1]))
        h = np.interp(vs, V[:, 0], V[:, 1]) * np.clip(ra, .6, 1.6)
        o[s] = np.stack([oc.cx + s * h * u, y_of(vs)], 1)
    C.jaw = {s: (len(fit[s]), round(float(np.mean([b for _, b in fit[s]])), 3) if fit[s] else None) for s in (-1, 1)}
    top = [[oc.cx, float(y_of(np.array(-1.5)))]]
    return np.concatenate([top, o[1], [[oc.cx, c]], o[-1][::-1]]).tolist()


# ---------------------------------------------------------------------------------------------------- eyes
def eye(oc, s):
    """eye data of a side; a missing side is the mirror image of the other"""
    E = oc.c.get('eyes', {})
    if s in E:
        return E[s]
    o = 'r' if s == 'l' else 'l'
    f = lambda p: [2 * oc.cx - p[0], *p[1:]]
    deep = lambda v: v if not isinstance(v, list) or not v else f(v) if np.ndim(v[0]) == 0 else [deep(q) for q in v]      # "exact": true stays
    return {k: deep(v) for k, v in copy.deepcopy(E[o]).items()}


def inside(p, poly):
    return cv2.pointPolygonTest(np.asarray(poly, np.float32)[:, :2].reshape(-1, 1, 2), (float(p[0]), float(p[1])), True)


def eye_cut(oc, n, c):
    """cut data of one eye layer"""
    from .cut import many, smooth_curve
    e = eye(oc, side(n))
    kind = c['eye']
    d = {k: v for k, v in c.items() if k != 'eye'}
    if kind == 'white':
        # the white goes on below the upper lash, so nothing opens when the lids move
        q = smooth_curve(e['open'], True, 1.)[:-1]
        lash = many(e.get('lash')) or [[[0, 0], [1, 0], [0, 1]]]
        t = np.roll(q, -1, 0) - np.roll(q, 1, 0)
        nrm = np.stack([t[:, 1], -t[:, 0]], 1) / np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
        a = .5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
        nrm = nrm if a > 0 else -nrm
        g = oc.unit / 95
        w = np.array([2.6 * g if max(inside(p + v * 1.6 * g, l) for l in lash) > 0 else 0. for p, v in zip(q, nrm)])
        w = np.convolve(np.concatenate([w[-3:], w, w[:3]]), np.ones(7) / 7, 'valid')
        edge = q + nrm * w[:, None]                                 # the covered margin stays well inside the lash, or the white shows above it
        for j, p in enumerate(edge):
            if w[j] > 1.2 * g:
                deep = [max(inside(p + (q[j] - p) * v, l) for l in lash) for v in np.linspace(0, 1.6, 17)]
                edge[j] = p + (q[j] - p) * np.linspace(0, 1.6, 17)[int(np.argmax(np.array(deep) > 2. * g)) if max(deep) > 2. * g else int(np.argmax(deep))]
        edge = np.stack([np.convolve(np.concatenate([edge[-2:, i], edge[:, i], edge[:2, i]]), np.ones(5) / 5, 'valid') for i in (0, 1)], 1)
        x = np.linspace(q[:, 0].min() + 1, q[:, 0].max() - 1, 9)      # middle line between the lids: the shading of the white follows it
        i0, i1 = np.argmin(q[:, 0]), np.argmax(q[:, 0])
        a, b = (q[i0:i1 + 1], np.concatenate([q[i1:], q[:i0 + 1]])[::-1]) if i0 < i1 else (np.concatenate([q[i0:], q[:i1 + 1]]), q[i1:i0 + 1][::-1])
        y = [(np.interp(v, a[:, 0], a[:, 1]) + np.interp(v, b[:, 0], b[:, 1])) / 2 for v in x]
        return {**d, 'poly': e['open'], 'seen': e.get('seen'), 'shape': edge[::2].tolist(), 'fill': 'strand', 'guide': np.stack([x, y], 1).tolist()}
    if kind == 'iris':
        return {**d, 'ellipse': e['iris'], 'clip': e['open'], 'lines': True}
    if kind == 'shine':
        return {**d, 'poly': e['shine'], 'lift': True, 'floor': .1, 'sign': 'light', 'hidden': False}
    if e.get('exact') and kind in ('lash', 'lashlow', 'crease'):    # outlines read at 20x: complete shapes with their own clean edge
        return {**d, 'exact': e[dict(lash='lash', lashlow='low', crease='crease')[kind]], 'core': True, 'lift': True}
    if kind == 'lash':
        return {**d, 'poly': e['lash'], 'lift': True, 'sign': 'dark'}
    if kind == 'lashlow':
        return {**d, 'poly': e['low'], 'lift': True, 'sign': 'dark'}
    if kind == 'crease':
        return {**d, 'band': e['crease'], 'lift': True, 'sign': 'dark'}
    if kind == 'lashshut':
        return {**d, 'drawn': True}
    raise ValueError(f'{n}: unknown eye layer "{kind}"')


def fit_iris(C, s):
    """the given ellipse moved onto the dark rim of the iris (at most a few px), judged where the iris is visible"""
    from scipy.optimize import minimize
    from .cut import smooth_curve
    e = eye(C.oc, s)
    if e.get('fit') is False:
        return e['iris']
    k, L = C.k, cv2.GaussianBlur(C.a[..., :3] @ np.array([.3, .59, .11], np.float32), (0, 0), .25 * C.k)
    op = smooth_curve(e['open'], True, 1.)[:, :2].astype(np.float32).reshape(-1, 1, 2)
    t = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    e0 = np.array(e['iris'], float)
    P = lambda v, r: np.stack([v[0] + v[2] * r * np.cos(t), v[1] + v[3] * r * np.sin(t)], 1)
    ok = np.array([cv2.pointPolygonTest(op, (float(x), float(y)), True) > 1.2 for x, y in P(e0, 1.06)])
    if ok.sum() < 30:
        return e['iris']
    at = lambda q: cv2.remap(L, ((q[:, 0] - C.o[0]) * k - .5).astype(np.float32), ((q[:, 1] - C.o[1]) * k - .5).astype(np.float32), cv2.INTER_LINEAR).ravel()
    d = 1.1 / e0[2]
    cost = lambda v: -float(np.mean((at(P(v, 1 + d)) - at(P(v, 1 - d)))[ok])) + .004 * max(1., 13 / e0[2]) ** 2 * float(((v - e0) ** 2).sum())
    r = min((minimize(cost, e0 + np.array(q), method='Nelder-Mead', options=dict(xatol=.02, fatol=1e-5, maxiter=300)) for q in ((0, 0, 0, 0), (.8, 0, .5, .3), (-.8, 0, -.5, -.3))), key=lambda q: q.fun)
    m = 2.5 * min(1., e0[2] / 13)                                   # a small iris may move and grow less
    hit = lambda v: float(((at(P(v, 1 + d)) - at(P(v, 1 - d)))[ok] > .10).mean())      # share of the rim where it gets lighter outwards
    w = np.clip(r.x, e0 - m, e0 + m)
    if np.abs(r.x - e0).max() > 2 * m or hit(e0) > .9 or hit(w) < hit(e0):      # something else was found, or the given numbers lie on the rim already
        return e['iris']
    v = np.clip(r.x, e0 - m, e0 + m)
    e['iris'] = [round(float(q), 2) for q in v]
    return e['iris']


def eye_mesh(p, V=(11, 5), m=.6):
    """eye white resampled into a mesh whose first row runs along its upper edge and whose last row along its lower edge"""
    from .template import paint_box
    a = np.asarray(p['img'])[..., 3] > .5
    k, box = p.get('res', 4), paint_box(p)
    xs = np.nonzero(a.any(0))[0]
    top, bot = a[:, xs].argmax(0).astype(float), (a.shape[0] - a[::-1][:, xs].argmax(0)).astype(float)
    x = np.linspace(xs[0] - m * k, xs[-1] + 1 + m * k, V[0])
    f = lambda v: np.interp(x, xs + .5, np.convolve(np.pad(v, k, mode='edge'), np.ones(2 * k + 1) / (2 * k + 1), 'valid'))
    t, b = f(top) - m * k, f(bot) + m * k
    y = t + (b - t) * np.linspace(0, 1, V[1])[:, None]
    rest = np.stack([np.broadcast_to(x, y.shape) / k + p['ox'], y / k + p['oy']], -1).reshape(-1, 2)
    img = to_mesh(p, rest, V, (max(8, int((b - t).max())), int(x[-1] - x[0])))
    return {**p, 'img': img, 'V': list(V), 'rest': rest, 'box': box, 'lids': True}


def lash_mesh(oc, n, p, white, cell=3.6):
    """upper lash resampled into a mesh whose rows run along the edge of the lid: one row on the edge, rows above it for spikes, rows below it for the
    corner line. So one single picture of the lash can bend from the open eye to the closed one"""
    from .cut import smooth_curve
    a, k, s = np.asarray(p['img'])[..., 3] > .5, p.get('res', 4), side(n)
    xs = np.nonzero(a.any(0))[0]
    bx = np.asarray(white['box'], float) if white.get('box') is not None else None
    e = eye(oc, s) if oc.c.get('eyes') else {}
    x0, x1 = p['ox'] + xs[0] / k - .8, p['ox'] + (xs[-1] + 1) / k + .8
    x = np.linspace(x0, x1, max(15, int(round((x1 - x0) / (cell * oc.unit / 95)))))
    if e.get('open'):                                               # upper boundary of the opening
        q = smooth_curve(e['open'], True, .5)[:, :2]
        i, j = np.argmin(q[:, 0]), np.argmax(q[:, 0])
        u, l = (q[i:j + 1], np.concatenate([q[j:], q[:i + 1]])) if i < j else (q[j:i + 1][::-1], np.concatenate([q[i:], q[:j + 1]]))
        u = u if u[:, 1].mean() < l[:, 1].mean() else l
        u = u[np.argsort(u[:, 0])]
    else:
        r = np.asarray(white['rest'], float).reshape(white['V'][1], white['V'][0], 2)[0]
        u = r[np.argsort(r[:, 0])] + [0, .8]
    c0, c1 = u[0, 0], u[-1, 0]
    low = np.array([(np.nonzero(a[:, c])[0].max() + 1) / k + p['oy'] if a[:, c].any() else np.nan for c in range(a.shape[1])])      # lower edge of the paint
    lx = p['ox'] + (np.arange(a.shape[1]) + .5) / k
    ok = np.isfinite(low)
    g = .035 * oc.unit
    out = x < c0 - g if s == 'l' else x > c1 + g                     # the wing: beyond the outer corner the row follows the lower edge of the paint
    inn = x > c1 if s == 'l' else x < c0
    y = np.interp(x, u[:, 0], u[:, 1])
    y[inn] = np.interp(x[inn], lx[ok], low[ok])
    y[out] = np.interp(x[out], lx[ok], low[ok])
    j = np.nonzero(out)[0]                                          # the corner line starts there: its lower end is no lower edge of the wing
    if len(j):
        near = j[np.abs(x[j] - (c0 if s == 'l' else c1)) < .13 * oc.unit]
        keep = np.setdiff1d(np.arange(len(x)), near)
        y[near] = np.interp(x[near], x[keep], y[keep])
    y = np.convolve(np.pad(y, 1, mode='edge'), [.2, .6, .2], 'valid')
    top = np.array([(np.nonzero(a[:, int(np.clip(round((v - p['ox']) * k), 0, a.shape[1] - 1))])[0].min()) / k + p['oy'] if a[:, int(np.clip(round((v - p['ox']) * k), 0, a.shape[1] - 1))].any() else np.nan for v in x])
    up, dn = float(np.nanmax(y - top)) + 1.2, max(1.6, float(np.nanmax(np.interp(x, lx[ok], low[ok]) - y)) + 1.)
    r = np.array([-up, -.5 * up, 0., dn / 3, 2 * dn / 3, dn])
    rest = np.stack([np.broadcast_to(x, (6, len(x))), y + r[:, None]], -1)
    img = to_mesh(p, rest.reshape(-1, 2), (len(x), 6), (int((up + dn) * k * 1.4), int((x1 - x0) * k * 1.1)))
    return {**p, 'img': img, 'V': [len(x), 6], 'rest': rest.reshape(-1, 2), 'edge': y, 'rows': r}


def shut_line(T, s, bx, thick, tip, close=None):
    """line of the closed eye in the box of the eye white: (n, 3) x, y, thickness from the inner to the outer corner, and the wing that goes on to the tip of the lash"""
    wh = bx[2:] - bx[:2]
    c = np.array(T['closed'])
    c[:, 1], c[:, 2] = np.polyval(np.polyfit(c[:, 0], c[:, 1], 3), c[:, 0]), np.clip(np.polyval(np.polyfit(c[2:-2, 0], c[2:-2, 2], 2), c[:, 0]), .2 * np.median(c[:, 2]), None)
    x = c[:, 0] if s == 'l' else 1 - c[:, 0]
    t = c[:, 2] / max(np.median(c[8:17, 2]), 1e-6)
    o = close or {}
    if o.get('bow') is not None:                                    # against the straight line between both corners
        a = np.interp(c[:, 0], [c[:, 0].min(), c[:, 0].max()], [c[c[:, 0].argmin(), 1], c[c[:, 0].argmax(), 1]])
        c[:, 1] = a + (c[:, 1] - a) * float(o['bow'])
    line = np.stack([bx[0] + x * wh[0], bx[1] + c[:, 1] * wh[1] + float(o.get('down', 0)), np.minimum(t, 1.15) * thick * .92], 1)
    f = -1 if s == 'l' else 1                                        # outward
    line = line[np.argsort(f * line[:, 0])]                          # inner corner first, outer corner last
    line[0, 2], line[1, 2] = .3, line[1, 2] * .6
    end = line[-3, :2]
    dx = abs(tip[0] - end[0])
    wing = [[*line[-6, :2], thick * .8], [*end, thick * .72], [end[0] + f * dx * .5, end[1] + .06 * wh[1] - .02 * dx, thick * .5], [end[0] + f * dx, end[1] - .30 * dx, .25]]
    return line, wing


def lash_shut(oc, C, parts):
    """closed lash: middle line of the template in the box of the own eye white, own thickness, own colour, own wing"""
    from .template import load, paint_box
    from .cut import brush
    T, o = load(), {}
    for n in oc.by_role('lashshut'):
        s = side(n)
        W, L = 'White.' + s, 'Lash.' + s
        if W not in parts or L not in parts or T.get('closed') is None:
            continue
        e = eye(oc, s)
        bx = paint_box(parts[W])
        wh = bx[2:] - bx[:2]
        a = np.asarray(parts[L]['img'], np.float32)
        a = a / 255 if a.max() > 1.5 else a
        r = parts[L].get('res', oc.texels)
        q = a[..., 3] > .9
        col = np.median(a[q][:, :3], 0)
        ys, xs = np.nonzero(a[..., 3] > .5)
        px, py = xs / r + parts[L]['ox'], ys / r + parts[L]['oy']
        mid = (px > bx[0] + .25 * wh[0]) & (px < bx[2] - .25 * wh[0])
        thick = mid.sum() / r / r / (.5 * wh[0])                    # own lash thickness over the middle of the eye
        if e.get('shut'):
            cur = e['shut']
        else:
            f = -1 if s == 'l' else 1                                # outward
            line, wing = shut_line(T, s, bx, thick, np.array([px[np.argmax(f * px)], py[np.argmax(f * px)]]))
            cur = [line[:-2].tolist(), wing]
            for g, h in ((.80, .30), (.93, .24)):                    # two short spikes near the outer corner
                j = line[int(g * (len(line) - 1))]
                cur.append([[j[0] - f * .06 * wh[0], j[1] - .2 * thick, thick * .5], [j[0] + f * .05 * wh[0], j[1] - .5 * thick - .1 * wh[1], thick * .3], [j[0] + f * .15 * wh[0], j[1] - .5 * thick - h * wh[1], .2]])
        k = oc.texels
        P = np.concatenate([np.asarray(v, float)[:, :2] for v in cur])
        lo = np.floor(P.min(0) - thick - 2)
        hi = np.ceil(P.max(0) + thick + 2)
        m = brush(cur, (int((hi[1] - lo[1]) * k), int((hi[0] - lo[0]) * k)), k, lo)
        img = np.dstack([np.broadcast_to(col, m.shape + (3,)), m]).astype(np.float32)
        o[n] = dict(ox=float(lo[0]), oy=float(lo[1]), img=img, res=k, drawn=True)
    return o


def to_mesh(p, rest, V, size):
    """paint of a part resampled into the texture of a mesh whose rest places are given"""
    w, h = V
    r = np.asarray(rest, np.float32).reshape(h, w, 2)
    H, W = size
    u, v = np.meshgrid((np.arange(W) + .5) / W * (w - 1), (np.arange(H) + .5) / H * (h - 1))
    q = cv2.remap(r, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = np.asarray(p['img'], np.float32)
    k = p.get('res', 4)
    a = np.dstack([a[..., :3] * a[..., 3:], a[..., 3:]])
    x, y = (q[..., 0] - p['ox']) * k - .5, (q[..., 1] - p['oy']) * k - .5
    o = cv2.remap(a, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    c = o[..., :3] / np.maximum(o[..., 3:], 1e-3)
    from .cut import nearest
    m = o[..., 3] > .15
    return np.dstack([nearest(c, m) if m.any() else c, o[..., 3]])


# ---------------------------------------------------------------------------------------------------- moods with paint of their own
def moods(oc, C, parts):
    """blush: a soft patch with three strokes below the eye. glow: the own iris in light, it rides on the iris"""
    o, k, u = {}, 8, oc.unit
    for n in oc.by_role('blush'):
        e, f = np.asarray(eye(oc, side(n))['open'], float)[:, :2], -1 if side(n) == 'l' else 1
        c = oc[n].get('cut') or {}
        w, h = [float(v) * u for v in c.get('size', (.42, .22))]
        x, y = np.asarray(c.get('at', ((e[:, 0].min() + e[:, 0].max()) / 2 + f * .06 * u, e[:, 1].max() + .20 * u)), float)
        W, H = int(2 * w * k), int(2 * h * k)
        a, b = np.meshgrid((np.arange(W) + .5) / W * 2 - 1, (np.arange(H) + .5) / H * 2 - 1)
        m = np.clip(1 - np.sqrt(a ** 2 + b ** 2), 0, 1)
        m = m * m * (3 - 2 * m) * .62
        from .cut import brush, color
        rgb = np.asarray(color(c.get('color', '#f0506a'), oc), float)
        l = [[[x + q * u - .045 * u, y + .05 * u, .5], [x + q * u, y, .020 * u], [x + q * u + .035 * u, y - .05 * u, .4]] for q in (-.11, 0., .11)]
        s_ = brush(l, (H, W), k, np.array([x - w, y - h]))
        o[n] = dict(ox=float(x - w), oy=float(y - h), img=np.dstack([np.broadcast_to(rgb, (H, W, 3)), np.maximum(m, .8 * s_)]).astype(np.float32), res=k, drawn=True)
    for n in oc.by_role('glow'):
        p = parts.get('Iris' + n[len(n.split('.')[0]):])
        if p is None:
            continue
        a = np.asarray(p['img'], np.float32).copy()
        a = a / 255 if a.max() > 1.5 else a
        r = p.get('res', oc.texels)
        m = a[..., 3] > .5
        hue = np.median(a[m][:, :3][np.argsort(np.ptp(a[m][:, :3], axis=1))[-max(1, m.sum() // 3):]], 0)
        c = a[..., :3]
        lit = 1 - (1 - c) * (1 - np.clip(hue * 1.15, 0, 1)) * (1 - .55 * c)
        d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) / r
        rim = np.exp(-((d - .06 * u * .5) / (.035 * u)) ** 2)[..., None]
        a[..., :3] = np.clip(lit + rim * .35 * np.clip(hue + .25, 0, 1), 0, 1)
        o[n] = {**{q: v for q, v in p.items() if q not in ('hid',)}, 'img': a, 'drawn': True}
    return o
