"""Legs: two soft rods between the hips and the floor.

Each leg has a hip joint, a knee and an ankle, read from its paint. A pose says where those three go; everything on the leg (shorts, thigh, stocking,
boot, laces) follows one smooth middle line, so nothing on it moves against its neighbour and the leg keeps its length and its width.
  turn   the hips carry the thighs along completely, the feet follow by a part ("feet") and come closer together, the knees lead towards the side the
         character looks to, the paint goes round the leg and the toes point there ("pivot")
  lean   weight shift: the hips move over feet that nearly stay ("lean")
  up, down, breath   the hips rise and sink between the same feet
  lag    the knees arrive a little later than the hips (hidden track 5, moved by the pendulum "Legs")
"stance" is the distance of the feet at rest as a share of the drawn one: with feet far apart every shift of the hips makes the legs a slanted frame.

Settings (knee and lag in px, normally by the size of the figure): "lower": {"stance": 1, "feet": .5, "lean": .2, "pivot": 25, "knee": 8, "lag": 6} in oc.json."""
import math
import numpy as np
import torch
from .config import side

LEGS = dict(stance=1., feet=.5, lean=.2, pivot=25., knee=8., lag=6.)
TRACK = 5


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def parts_of(oc, names):
    return [n for n in names if oc[n]['block'] and oc[n]['role'] == 'leg']


class Legs:
    def __init__(s, R):
        oc, L = R.oc, R.L
        s.R, s.o = R, {**LEGS, **{k: LEGS[k] * oc.bu / 95 for k in ('knee', 'lag')}, **{k: v for k, v in (oc.c.get('lower') or {}).items() if k in LEGS}}
        s.on = parts_of(oc, L.ix)
        s.v = L.rest.cpu().numpy().astype(float)
        m = oc.marks
        s.yh, s.yk, s.yf = m['hip'], m['knee'], m['foot']
        s.ya = s.yk + .78 * (s.yf - s.yk)                           # ankle: from here on the foot stays level
        s.u = oc.bu
        s.leg = {}
        for q in 'lr':
            a = s._span([n for n in s.on if side(n) == q])
            if a is None:
                return s.leg.clear()
            s.leg[q] = a
        s.mid = float(np.mean([s.at(q, s.yf)[0] for q in 'lr']))

    def _span(s, names):
        """middle and half width of a leg by height, from its paint"""
        L, H = s.R.L, int(s.yf) + 40
        lo, hi = np.full(H, np.inf), np.full(H, -np.inf)
        for n in names:
            i = L.ix[n]
            (x, y), (W, h) = [[int(c) for c in q] for q in (L.posi[i], L.szi[i])]
            a = (L.alp[0, y:y + h, x:x + W] > .5).cpu().numpy()
            j = slice(int(L.vo[i]), int(L.vo[i + 1]))
            (x0, y0), (x1, y1) = s.v[j].min(0), s.v[j].max(0)
            r = np.flatnonzero(a.any(1))
            if not len(r):
                continue
            Y = np.clip(np.round(y0 + (r + .5) / h * (y1 - y0)).astype(int), 0, H - 1)
            np.minimum.at(lo, Y, x0 + a[r].argmax(1) / W * (x1 - x0))
            np.maximum.at(hi, Y, x0 + (W - a[r][:, ::-1].argmax(1)) / W * (x1 - x0))
        y = np.flatnonzero(hi > lo)
        if len(y) < 50:
            return None
        k = np.arange(-25, 26)
        b = np.exp(-(k / 12.) ** 2)
        g = np.arange(H)
        f = lambda c: np.convolve(np.pad(np.interp(g, y, c[y]), 25, mode='edge'), b / b.sum(), 'valid')
        w, z = f((hi - lo) / 2), int(s.yf - .3 * s.u)               # the rounded lower edge of the sole does not count
        w[z:] = w[z]
        return f((lo + hi) / 2), w

    def at(s, q, y):
        """middle and half width of leg q at the heights y"""
        g = np.arange(len(s.leg[q][0]))
        return np.interp(y, g, s.leg[q][0]), np.interp(y, g, s.leg[q][1])

    def go(s, q, v, dh, dk, df, turn=0.):
        """points v of leg q for shifts of hip joint, knee (beside the straight way from hip to foot) and foot; turn -1..1"""
        y, (c, w) = v[:, 1], s.at(q, v[:, 1])
        ax, hk, ka = s.ya, s.yk - s.yh, s.ya - s.yk
        k = dh[0] + (df[0] - dh[0]) * hk / (ax - s.yh) + dk         # the knee
        a, b = (k - dh[0]) / hk, (df[0] - k) / ka                   # slope of thigh and shin
        m = (a * ka + b * hk) / (hk + ka)
        def herm(t, h, p0, p1, m0, m1):
            return (2 * t ** 3 - 3 * t ** 2 + 1) * p0 + (t ** 3 - 2 * t ** 2 + t) * h * m0 + (3 * t ** 2 - 2 * t ** 3) * p1 + (t ** 3 - t ** 2) * h * m1
        def way(y):
            t1, t2 = (y - s.yh) / hk, (y - s.yk) / ka
            return np.where(y < s.yh, dh[0] + a * (y - s.yh), np.where(y < s.yk, herm(t1, hk, dh[0], k, a, m), np.where(y < ax, herm(np.clip(t2, 0, 1), ka, k, df[0], m, 0.), df[0])))
        D, S = way(y), (way(y + 1) - way(y - 1)) / 2
        u = v[:, 0] - c
        up = dh[1] + (df[1] - dh[1]) * np.clip((y - s.yh) / (s.yf - s.yh), 0, 1)
        x = np.zeros(len(v))
        if turn:                                                    # paint goes round the leg, the outline stays; the foot gets longer towards the side it points to
            r, g = np.clip(u / np.maximum(w, 1), -1, 1), math.sin(math.radians(s.o['pivot'])) * turn
            toe = smooth((y - s.ya + .1 * s.u) / (.55 * (s.yf - s.ya)))
            x = g * (.55 + .25 * toe) * w * (1 - r * r) ** 2 + g * .75 * w * toe * (1 + r * np.sign(turn)) / 2
        return v + np.stack([D + x, up - u * S], 1)

    def still(s, q):
        """shift of the foot for the narrower stance"""
        return np.array([-(1 - s.o['stance']) * (s.at(q, s.yf)[0] - s.mid), 0.])

    def place(s, n, pelvis, pose):
        """places of part n. pelvis: function of points; pose: leg -> dict(dk, df, turn), df without the stance"""
        L = s.R.L
        v = s.v[int(L.vo[L.ix[n]]):int(L.vo[L.ix[n] + 1])]
        def leg(q):
            h = np.array([[s.at(q, s.yh)[0], s.yh]])
            p = pose(q)
            return s.go(q, v, (pelvis(h) - h)[0], p.get('dk', 0.), s.still(q) + p.get('df', 0.), p.get('turn', 0.))
        if side(n):
            return leg(side(n))
        # shorts: the upper edge belongs to the hips, each hem to its thigh
        r = smooth((v[:, 0] - s.mid) / (.3 * s.u) + .5)[:, None]
        t = smooth((v[:, 1] - s.yh - .1 * s.u) / (.6 * s.u))[:, None]
        return (1 - t) * pelvis(v) + t * ((1 - r) * leg('l') + r * leg('r'))

    def turned(s, tgt, pelvis, dx, width, g):
        """turn picture at the side g (-1 the viewer's left): dx way of the hips, width: how much narrower they look"""
        L, o = s.R.L, s.o
        def pose(q):
            near = (q == 'r') == (g < 0)
            f = s.at(q, s.yf)[0] + s.still(q)[0] - s.mid
            return dict(dk=g * o['knee'] * (1. if near else .4), df=np.array([o['feet'] * dx + width * f, 0. if near else -.04 * s.u]), turn=g)
        for n in s.on:
            tgt[int(L.vo[L.ix[n]]):int(L.vo[L.ix[n] + 1])] = s.place(n, pelvis, pose)

    def rest(s, hips):
        """stance and the ways for lean, up and down, breath and lag. hips(control) -> function of points: where the belt carries the hips"""
        R, L = s.R, s.R.L
        t = lambda a: torch.tensor(a, device=R.S.device, dtype=torch.float32)
        same = lambda v: v
        sl = {n: q[0] for n, q in R.slices().items()}
        z = {n: s.place(n, same, lambda q: {}) for n in s.on}
        k = lambda n: slice(int(L.vo[L.ix[n]]), int(L.vo[L.ix[n] + 1]))
        out = dict(l=-1., r=1.)
        dx = {c: float((hips(c)(np.array([[s.mid, s.yh]])) - [[s.mid, s.yh]])[0, 0]) for c in ('BodyZ', 'BodyY', 'Breath')}
        P = dict(BodyZ=lambda q: dict(df=np.array([s.o['lean'] * dx['BodyZ'], 0.]), dk=.25 * s.o['knee']), BodyY=lambda q: dict(dk=-.4 * s.o['knee'] * out[q]), Breath=lambda q: {})
        for n in s.on:
            if n not in sl:
                continue
            R.d0[sl[n]] = t(z[n] - s.v[k(n)])
            for c, p in P.items():
                R.S[sl[n], R.sw.index(c)] = t(s.place(n, hips(c), p) - z[n])
            R.S[sl[n], len(R.sw) + TRACK] = t(s.place(n, same, lambda q: dict(dk=s.o['lag'], df=np.array([.25 * s.o['lag'], 0.]))) - z[n])
