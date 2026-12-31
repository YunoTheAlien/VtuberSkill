"""Swing: how a lock bends (bend, set_hair) and what makes it move (settings, Pendulums).

A lock is a soft rod that is held at its root. Two channels move it: the swing of the whole lock and the lag of its outer half. Both turn every lock
the same way round, the tip of a hanging lock to the viewer's right, a flick on the right side up. That is what hair does when the head tilts.

The pendulums use the arithmetic of the physics in Live2D, so a preview or a test shows what VTube Studio will do with the same numbers."""
import json, math, os
import numpy as np
import torch
from .config import base, side, ASSETS

# kind of hair -> channel of the swing, hidden track of the lag
GROUP = dict(crown=('HairFront', 0), fringe=('HairFront', 0), bang=('HairFront', 0), sidelock=('HairSide', 1), flick=('Twin', 2), hang=('Twin', 2), backhair=('Twin', 2), nape=('Twin', 2),
             pigtail=('Twin', 2), hairtie=('Twin', 2))


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def line_of(oc, n, p=None):
    """middle line of a lock from root to tip in its own picture (px): the neutral one, for a twin the side picture"""
    from .cut import resolve, lock_line, smooth_curve
    c = resolve(oc, n)
    l = lock_line(c) if c else []
    if len(l) == 1 and len(l[0]) > 1:
        return smooth_curve(np.asarray([q[:2] for q in l[0]], float), False, 2.)
    if l:                                                           # an area of several strokes: straight from their beginnings to their ends
        a, b = np.mean([q[0][:2] for q in l], 0), np.mean([q[-1][:2] for q in l], 0)
        return np.linspace(a, b, 30)
    if p is not None and p.get('root') is not None and p.get('tip') is not None:
        return np.linspace(np.asarray(p['root'], float)[:2], np.asarray(p['tip'], float)[:2], 30)
    return None


def bend(line, pts, deg, lag):
    """offsets of the points (n, 2) for one unit of swing and one unit of lag; deg, lag: angle of the outer end"""
    c = np.asarray(line, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    n = max(s[-1], 1e-6)
    q = np.linspace(0, n, 60)
    c = np.stack([np.interp(q, s, c[:, i]) for i in (0, 1)], 1)
    t = np.gradient(c, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
    turn = lambda v: np.stack([v[..., 1], -v[..., 0]], -1)          # a quarter turn that sends "down" to "right"
    pts = np.asarray(pts, float)
    d2 = ((pts[:, None] - c[None]) ** 2).sum(-1)
    w = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * ((.07 * n) ** 2 + .1 * d2.min(1, keepdims=True))))
    w /= w.sum(1, keepdims=True)
    o = []
    for a, g in ((deg, smooth(q / n / .55)), (lag, smooth((q / n - .4) / .6))):
        way = turn(t) * g[:, None] * (n / 59)
        way = np.cumsum(way, 0) - way / 2
        o.append(math.radians(a) * (w @ (way - turn(c) * g[:, None]) + (w @ g)[:, None] * turn(pts)))
    return o


def rod(line, pts, deg, lag):
    """a rod that really turns, held at its first point: offsets for Tail and TailTip and for their squares and product, so that a wide swing makes nothing
    longer. deg, lag: angle of the outer end at one unit, for the whole rod and for its outer half"""
    c = np.asarray(line, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    n = max(s[-1], 1e-6)
    q = np.linspace(0, n, 160)
    c = np.stack([np.interp(q, s, c[:, i]) for i in (0, 1)], 1)
    pts = np.asarray(pts, float)
    d2 = ((pts[:, None] - c[None]) ** 2).sum(-1)
    w = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * ((.03 * n) ** 2 + .05 * d2.min(1, keepdims=True))))
    w /= w.sum(1, keepdims=True)
    g, h = math.radians(deg) * smooth(q / n / .6), math.radians(lag) * smooth((q / n - .35) / .65)

    def at(a, b):
        f = -(a * g + b * h)                                        # positive: the end of a hanging rod goes to the viewer's right
        co, si = np.cos(f), np.sin(f)
        turn = lambda v: np.stack([v[..., 0] * co - v[..., 1] * si, v[..., 0] * si + v[..., 1] * co], -1)
        e = np.diff(c, axis=0, prepend=c[:1])
        mid = turn(e)
        C = c[0] + np.cumsum(mid, 0)
        return np.einsum('pq,pqi->pi', w, C[None] + turn(pts[:, None] - c[None])) - np.einsum('pq,pqi->pi', w, c[None] + (pts[:, None] - c[None]))
    A, B = [at(1, 0), at(-1, 0)], [at(0, 1), at(0, -1)]
    X = (at(.8, .8) + at(-.8, -.8) - at(.8, -.8) - at(-.8, .8)) / (4 * .64)
    return {'Tail': (A[0] - A[1]) / 2, 'TailTip': (B[0] - B[1]) / 2, 'Tail*Tail': (A[0] + A[1]) / 2, 'TailTip*TailTip': (B[0] + B[1]) / 2, 'Tail*TailTip': X}


SLAT = dict(deg=7., lag=4., under=6.)                               # degrees at Skirt 1, of the lag of single slats, of the back of the skirt


def slats(R, track=4):
    """pleats: every slat is stiff and turns about its own hinge at the belt. All go the same way, no two by the same amount, and each has a lag of its
    own (hidden track 4), so neighbours slide over each other a little"""
    oc, o = R.oc, {**SLAT, **(R.oc.c.get('skirt') or {})}
    k = 0
    for n, (sl, w, h) in R.slices().items():
        if oc[n]['role'] != 'skirt':
            continue
        p = (R.L.rest[R.fv][sl]).cpu().numpy().astype(float)
        c = (oc[n].get('cut') or {}).get('slat')
        if c is None:                                               # the back: it goes along less
            y0 = np.quantile(p[:, 1], .02)
            d = np.stack([math.radians(o['under']) * np.maximum(p[:, 1] - y0, 0), 0 * p[:, 0]], 1)
            R.Sk[sl] = torch.tensor(d, device=R.Sk.device, dtype=torch.float32)
            continue
        from .cut import resolve
        x, y = hinge(resolve(oc, n)['slat'], oc)
        t = np.stack([p[:, 1] - y, -(p[:, 0] - x)], 1)
        i = np.interp(x, [oc.cx - 1.4 * oc.unit, oc.cx + 1.4 * oc.unit], [0, 9])
        R.Sk[sl] = torch.tensor(math.radians(o['deg']) * (1 + .22 * math.sin(1.9 * i + .6)) * t, device=R.Sk.device, dtype=torch.float32)
        R.S[sl, len(R.sw) + track] = torch.tensor(math.radians(o['lag']) * math.cos(1.7 * i) * t, device=R.S.device, dtype=torch.float32)


def hinge(c, oc):
    """middle of the upper edge of a slat, on the lower edge of the belt"""
    w = np.asarray(oc.c['lower']['waist'], float)
    l, r = [np.asarray(c[q], float) for q in ('left', 'right')]
    x = (l[0, 0] + r[0, 0]) / 2
    return x, float(np.interp(x, w[:, 0], w[:, 1]))


def waist_map(slats, oc):
    """(n, 2) points of a pleated skirt -> x on the belt of the line they hang from. One smooth function fitted to the edges of all slats"""
    if not slats:
        return None
    P, V = [], []
    for c in slats:
        for q in ('left', 'right'):
            e = np.asarray(c[q], float)
            y = np.linspace(e[0, 1], e[-1, 1], 12)
            P.append(np.stack([np.interp(y, e[:, 1], e[:, 0]), y], 1))
            V.append(np.full(12, e[0, 0]))
    P, V = np.concatenate(P), np.concatenate(V)
    y0 = P[:, 1].min()

    def base_(p):
        u, h = (p[:, 0] - oc.cx) / oc.unit, (p[:, 1] - y0) / oc.unit
        return np.stack([np.ones_like(u), h, u, u * h, u * h * h, u ** 2, u ** 2 * h, u ** 3, u ** 3 * h], 1)
    A = base_(P)
    c = np.linalg.solve(A.T @ A + 1e-4 * np.eye(A.shape[1]), A.T @ V)
    return lambda p: base_(p) @ c


def twin_of(oc, n):
    c = oc[n].get('cut')
    return c.get('twin') if isinstance(c, dict) else None


def places(R, parts, n, sl):
    """places of the vertices of a part in its own picture. A twin is bent there: offsets are added after the head turn, and in front
    coordinates the squeezed far side would smear"""
    if twin_of(R.oc, n):
        p, i = parts[n], R.L.ix[n]
        k = p.get('res') or R.oc.texels
        st = R.L.st[int(R.L.vo[i]):int(R.L.vo[i + 1])].cpu().numpy().astype(float)
        return st * [p['img'].shape[1] / k, p['img'].shape[0] / k] + [p['ox'], p['oy']]
    return (R.L.rest[R.fv][sl] + R.d0[sl]).cpu().numpy().astype(float)


def set_hair(R, parts):
    """channels of all hair and of its shadow on the face -> {name: offsets (vertices, channels, 2)}"""
    oc, o, front = R.oc, {}, {}
    for n, (sl, w, h) in R.slices().items():
        r = oc[n]['role']
        if r not in GROUP:
            continue
        p, pts = parts[n], places(R, parts, n, sl)
        l = line_of(oc, n, p)
        if l is None:
            top, low = pts[pts[:, 1] <= np.quantile(pts[:, 1], .1)].mean(0), pts[pts[:, 1] >= np.quantile(pts[:, 1], .9)].mean(0)
            l = np.linspace(top, low, 30)
        long = np.linalg.norm(np.diff(l, axis=0), axis=1).sum() / oc.unit
        k = float(p.get('soft', 1.)) * np.clip(long / .8, .5, 1.15) ** .5       # short ends are stiffer
        a = float(oc[n]['swing']) * k
        S = np.zeros((len(pts), R.ns, 2))
        ch, tr = GROUP[r]
        S[:, R.sw.index(ch)], S[:, len(R.sw) + tr] = bend(l, pts, a, 1.1 * a)
        o[n] = S
        if ch == 'HairFront':
            front.setdefault(oc[n]['cut']['view'] if twin_of(oc, n) else '', []).append((l, a))
    for n, (sl, w, h) in R.slices().items():                        # the shadow on the face goes with the locks above it
        locks = front.get(oc[n]['cut']['view'] if twin_of(oc, n) else '')
        if oc[n]['role'] == 'hairshade' and locks:
            pts, W, V = places(R, parts, n, sl), 0., 0.
            for l, a in locks:
                d = np.sqrt(((pts[:, None] - l[None]) ** 2).sum(-1)).min(1)
                g = np.exp(-d ** 2 / (2 * (.1 * oc.unit) ** 2))[:, None] + 1e-9
                b = bend(l, pts, a, 1.1 * a)
                W, V = W + g, V + g * np.stack(b, 1).reshape(len(pts), 4)
            V = (V / W * .8).reshape(len(pts), 2, 2)
            S = np.zeros((len(pts), R.ns, 2))
            S[:, R.sw.index('HairFront')], S[:, len(R.sw)] = V[:, 0], V[:, 1]
            o[n] = S
    return o


# ---------------------------------------------------------------------------------------------------- pendulums
def settings(oc, R=None):
    """pendulums of this character: assets/motion/physics.json, changed by "physics" in oc.json (by name; null removes one).
    -> list of dict(name, inputs [[channel, X | Angle, weight, reflect]], chain [[length, mobility, delay, acceleration]], outputs [[channel, link, scale]])
    Channels: AngleX, AngleY, AngleZ, BodyX, BodyZ in; HairFrontL ... , h0L ... (hidden tracks) out. L is the viewer's left half"""
    f = json.load(open(os.path.join(ASSETS, 'motion', 'physics.json'), encoding='utf8'))
    J = {q['name']: q for q in f['pendulums']}
    for k, v in oc.c.get('physics', {}).items():
        if v is None:
            J.pop(k, None)
        else:
            J[k] = {**J.get(k, {'name': k}), **v}
    used = None
    if R is not None:
        m = (R.S * R.smask[..., None]).abs().amax((0, 2)).cpu().numpy() > 1e-3
        used = {q for q, v in zip(R.sw, m) if v} | {f'h{i}' for i in range(R.ns - len(R.sw)) if m[len(R.sw) + i]}
        used |= {'Skirt'} if float(R.Sk.abs().max()) > 1e-3 else set()
        used |= {'Dangle'} if float(R.dg.abs().max()) > 0 else set()
    o = []
    for q in J.values():
        for s in ('LR' if q.get('sides', True) else ('',)):
            out = [[c + s, l, k] for c, l, k in q['outputs'] if used is None or c in used]
            if not out:
                continue
            soft = q.get('right', 1.) if s == 'R' else 1.           # the right side swings a little slower: never two halves in step
            o.append(dict(name=q['name'] + {'L': ' left', 'R': ' right', '': ''}[s], outputs=out, chain=[[a, b, c * soft, d] for a, b, c, d in q['chain']],
                          inputs=[[c, t, w, bool(f) != (s == 'L' and c == 'AngleY')] for c, t, w, f in [(list(v) + [False])[:4] for v in q['inputs']]]))
    return o


RANGE = dict(AngleX=30., AngleY=30., AngleZ=30., BodyX=1., BodyZ=1.)
NORM = 10.                                                          # position and angle at the end of an input range


class Pendulums:
    """the physics of Live2D (CubismPhysics), step by step"""

    def __init__(s, sets):
        s.sets = sets
        s.st = [dict(p=np.cumsum([[0, 0]] + [[0, c[0]] for c in q['chain']], 0).astype(float), v=np.zeros((len(q['chain']) + 1, 2)), g=np.tile([0., 1.], (len(q['chain']) + 1, 1))) for q in sets]

    def step(s, u, dt):
        """u: values of the input channels -> values of the output channels"""
        o = {}
        for q, z in zip(s.sets, s.st):
            tx, an = 0., 0.
            for c, t, w, f in q['inputs']:
                v = np.clip(u.get(c, 0.) / RANGE[c], -1, 1) * NORM * (1 if f else -1) * w / 100
                if t == 'X':
                    tx += v
                else:
                    an += v
            a = math.radians(-an)
            p, vel, last = z['p'], z['v'], z['g']
            p[0] = [tx * math.cos(a), tx * math.cos(a) * math.sin(a)]
            g = np.array([math.sin(math.radians(an)), math.cos(math.radians(an))])
            for i, (r, mob, delay, acc) in enumerate(q['chain'], 1):
                old, d = p[i].copy(), delay * dt * 30.
                w = math.atan2(g[1], g[0]) - math.atan2(last[i, 1], last[i, 0])
                w = (w + math.pi) % (2 * math.pi) - math.pi
                w /= 5.
                e = p[i] - p[i - 1]
                x = math.cos(w) * e[0] - e[1] * math.sin(w)
                e = np.array([x, math.sin(w) * x + e[1] * math.cos(w)])
                n = e + vel[i] * d + g * acc * d * d
                p[i] = p[i - 1] + n / max(np.linalg.norm(n), 1e-9) * r
                if abs(p[i, 0]) < .001 * NORM:
                    p[i, 0] = 0.
                if d:
                    vel[i] = (p[i] - old) / d * mob
                last[i] = g
            for c, l, k in q['outputs']:
                e, f = p[l] - p[l - 1], p[l - 1] - p[l - 2] if l > 1 else np.array([0., 1.])
                w = math.atan2(e[1], e[0]) - math.atan2(f[1], f[0])
                o[c] = o.get(c, 0.) + ((w + math.pi) % (2 * math.pi) - math.pi) * k
        return o

    def run(s, U, fps=60., rest=1.):
        """U: channel -> values per frame. -> channel -> values; starts after `rest` seconds at the first frame"""
        n = len(next(iter(U.values())))
        for _ in range(int(rest * fps)):
            s.step({k: v[0] for k, v in U.items()}, 1 / fps)
        O = [s.step({k: v[i] for k, v in U.items()}, 1 / fps) for i in range(n)]
        return {k: np.array([o[k] for o in O]) for k in O[0]}
