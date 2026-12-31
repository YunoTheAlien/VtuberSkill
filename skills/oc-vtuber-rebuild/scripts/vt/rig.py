"""The rig: every mesh vertex has a rest place and a depth. Head and body turn in 3D; keyforms correct what a plain turn
gets wrong; sway channels and expression keys add offsets. The browser rig (assets/viewer/rig.js) repeats this file number for number.

Shapes: B poses, Nv vertices of all parts, Nf vertices that own numbers ('.r' parts reuse the numbers of '.l', mirrored)."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from .config import base, side, HIDDEN
from .render import D, render

KL = HIDDEN
KX = [-30., -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30]                     # turn knots; the middle one is the rest pose
EK = torch.tensor([0., .06, .15, .3, .5, .75, 1.], device=D)                      # lid openings with a keyform
GRID = ((-1., 0.), (1., 0.), (-1., .5), (0., .5), (1., .5), (-1., 1.), (0., 1.), (1., 1.))    # mouth form x opening; (0, 0) is the rest shape
KEYS = ['lid0', 'lid1', 'lid2', 'lid3', 'lid4', 'lid5', 'smile shut', 'wide'] + ['mouth%d' % i for i in range(8)] + ['U', 'O', 'pout', 'secret', 'puff', 'smile brow', 'smile open']
NE = len(KEYS)
VOW = dict(A=(-.35, .85), I=(0., .22), E=(-.1, .5))                               # vowels as points of the mouth grid
VS = .5                                                                           # a vowel slider at 0.5 is the full shape
NK, NY10 = 5, 10                                                                  # nod: turn knots -30, -15, 0, 15, 30 for down and for up
NF17 = ['X', 'BX', 'X2', 'X3', 'BX2', 'Y', 'Y2', 'Z', 'BZ', 'Z2', 'XY', 'XZ', 'YZ', 'BXBZ', 'Breath', 'Arm', '1']
EXKEYS = dict(eye=[0, 1, 2, 3, 4, 5, 6, 7, 18, 19, 20, 22], brow=[0, 1, 2, 3, 4, 5, 6, 7, 18, 19, 20, 21], mouth=list(range(8, 18)), wide=[7])
PER_VERTEX = ('z', 'd0', 'S', 'Rk', 'Ry', 'Sk', 'Ex', 'J')
GLOBAL = ('yk', 'bk', 'pit', 'rh', 'rb', 'TH', 'TB', 'prof')
WITHIN, EDGE = ('mouth', 'mouthin', 'mouthpout', 'lip', 'lipshade', 'teeth', 'tongue'), (1., 2.5)     # parts that stay inside the outline of the turned face; px kept free, px over which they are pressed together
CONTROLS = ['AngleX', 'AngleY', 'AngleZ', 'BodyX', 'BodyY', 'BodyZ', 'EyeL', 'EyeR', 'Smile', 'Wide', 'Form', 'Open', 'A', 'I', 'U', 'E', 'O', 'Pout', 'Secret', 'Puff', 'Skirt', 'Dangle', 'HX', 'HY']


def rest_pose(m=1, extra=(), **v):
    """controls of m poses at rest, some replaced: rest_pose(3, AngleX=[-30, 0, 30])"""
    from .config import CHANNELS
    t = {k: torch.zeros(m, device=D) for k in list(CONTROLS) + CHANNELS + list(extra)}
    t['EyeL'] += 1
    t['EyeR'] += 1
    t['lat'] = torch.zeros(m, 2, KL, device=D)
    for k, q in v.items():
        t[k] = torch.as_tensor(q, dtype=torch.float32, device=D).expand(m).clone() if k != 'lat' else torch.as_tensor(q, dtype=torch.float32, device=D)
    return t


def pl(p, v):
    """piecewise linear curve through points p at values v"""
    x = torch.tensor([float(a) for a, _ in p], device=D)
    y = torch.tensor([float(b) for _, b in p], device=D)
    i = torch.searchsorted(x, v.contiguous(), right=True).clamp(1, len(p) - 1)
    w = ((v - x[i - 1]) / (x[i] - x[i - 1])).clamp(0, 1)
    return y[i - 1] + (y[i] - y[i - 1]) * w


def mouth_fo(t):
    """form and opening of the mouth from its own controls and from vowel and mood sliders"""
    z = torch.zeros_like(t['AngleX'])
    f, o = t.get('Form', z) + 0., t.get('Open', z) + 0.
    for k, (a, b) in VOW.items():
        if k in t:
            f, o = f + a * t[k] / VS, o + b * t[k] / VS
    f = f - t.get('Pout', z) - t.get('Puff', z) / .65
    return f.clamp(-1, 1), o.clamp(0, 1)


def grid_feat(f, o):
    """weights of the eight mouth nodes away from rest"""
    b = o.clamp(0, 1) * 2
    hf = torch.stack([(-f).clamp(min=0), 1 - f.abs(), f.clamp(min=0)], 1)
    ho = torch.stack([(1 - b).clamp(min=0), 1 - (b - 1).abs(), (b - 1).clamp(min=0)], 1)
    return torch.stack([hf[:, int(p) + 1] * ho[:, int(q * 2)] for p, q in GRID], 1)


def nodfeat(t):
    x = (t['AngleX'].clamp(-29.999, 29.999) + 30) / 15
    i = x.long()
    f = x - i
    h = torch.zeros(len(x), NK, device=D)
    h.scatter_(1, i[:, None], (1 - f)[:, None])
    h.scatter_(1, i[:, None] + 1, f[:, None])
    y = t['AngleY'][:, None] / 10
    return torch.cat([h * y.clamp(max=0), h * y.clamp(min=0)], 1)


def nodflip(g):
    return torch.cat([g[:, :NK].flip(1), g[:, NK:].flip(1)], 1)


def hats(X):
    """weights of the 13 turn knots"""
    q = (X.clamp(-29.999, 29.999) + 30) / 5
    i = q.long()
    h = torch.zeros(len(X), 13, device=D)
    h.scatter_(1, i[:, None], (1 - (q - i))[:, None])
    h.scatter_(1, i[:, None] + 1, (q - i)[:, None])
    return h


class Rig:
    def __init__(s, L):
        oc = s.oc = L.oc
        s.L, s.nm = L, L.names
        s.rounds = oc.c.get('rounds', 'replace') == 'replace'       # "rounds": "add" in oc.json: U and O add up with form and opening (numbers read from clips that way)
        s.stiff = oc.c.get('motion', 'stiff') == 'stiff'            # "motion": "clips" in oc.json: nod, shift and roll of the head as they were read from clips
        s.cx, s.ny, s.hy, s.tie = oc.cx, oc.ny, oc.hy, .0015 * oc.unit
        v = L.rest.cpu().numpy()
        rng = lambda i: (int(L.vo[i]), int(L.vo[i + 1]))
        src, sg, z0, mir, ride, s.free = np.full(L.Nv, -1), np.ones(L.Nv, np.float32), np.zeros(L.Nv, np.float32), {}, {}, []
        for i, n in enumerate(s.nm):
            a, b = rng(i)
            z0[a:b] = L.z0.get(n) if n in L.z0 else oc.depth(n, v[a:b, 0], v[a:b, 1])
            at, l = oc[n], base(n) + '.l'
            if at['ride']:
                ride[i] = L.ix.get(f"{at['ride']}.{side(n)}", L.ix.get(at['ride']))
            elif side(n) == 'r' and l in L.ix and at['mirror'] and (L.vw[i], L.vh[i]) == (L.vw[L.ix[l]], L.vh[L.ix[l]]):
                mir[i] = L.ix[l]
            else:
                s.free.append(i)
        k = 0
        for i in s.free:
            a, b = rng(i)
            src[a:b] = np.arange(k, k + b - a)
            k += b - a
        for i, j in mir.items():
            (a, b), (c, d) = rng(i), rng(j)
            src[a:b] = src[c:d].reshape(L.vh[i], L.vw[i])[:, ::-1].ravel()
            sg[a:b] = -1
        for i, j in ride.items():
            (a, b), (c, d) = rng(i), rng(j)
            if b - a != d - c:
                raise ValueError(f'{s.nm[i]} rides on {s.nm[j]}: give both the same mesh')
            src[a:b], sg[a:b] = src[c:d], sg[c:d]
        s.Nf = k
        s.src, s.sg = torch.tensor(src, device=D), torch.tensor(sg, device=D)
        s.fv = torch.tensor([x for i in s.free for x in range(*rng(i))], device=D)
        per = lambda f, dt=torch.float32: torch.tensor([f(n) for n in s.nm], device=D, dtype=dt)[L.vp]
        # head weight: 1 on the head, 0 on the body, a ramp on the neck
        y0, y1 = oc.neckblend
        ramp = ((y1 - L.rest[:, 1]) / (y1 - y0)).clamp(0, 1)
        s.head = torch.where(per(lambda n: oc[n]['follow'] == 'neck', torch.bool), ramp, per(lambda n: float(oc[n]['follow'] == 'head')))
        # sway channels a part answers to
        s.sw = oc.sw
        s.ns = len(s.sw) + KL
        mk = np.zeros((L.N, s.ns), np.float32)
        for i, n in enumerate(s.nm):
            mk[i, 3] = 1
            for q in oc[n]['sway']:
                mk[i, len(s.sw) + int(q[1:]) if q[0] == 'h' and q[1:].isdigit() else s.sw.index(q)] = 1
            for q in oc.products:
                mk[i, s.sw.index(q)] = float(all(a in oc[n]['sway'] for a in q.split('*')))
        s.smask = torch.tensor(mk, device=D)[L.vp][s.fv]
        s.ev = torch.tensor([1. if q in oc.even else -1. for q in s.sw] + [-1.] * KL, device=D)
        s.loc = torch.tensor([1. if q in oc.local else 0. for q in s.sw] + [0.] * KL, device=D)
        em = np.zeros((L.N, NE), np.float32)
        for i, n in enumerate(s.nm):
            for q in oc[n]['expr']:
                em[i, EXKEYS[q]] = 1
        s.emask = torch.tensor(em, device=D)[L.vp][s.fv]
        # which half a vertex takes its values from: mirrored parts, and right parts with numbers of their own
        s.right = per(lambda n: side(n) == 'r' or oc[n]['half'] == 'r', torch.bool)
        # numbers of the rig
        s.z0 = torch.tensor(z0, device=D)[s.fv]
        zero = lambda *q: torch.zeros(*q, device=D)
        s.z, s.d0, s.S, s.Rk, s.Ry, s.Sk, s.Ex = s.z0.clone(), zero(k, 2), zero(k, s.ns, 2), zero(k, 12, 2), zero(k, NY10, 2), zero(k, 2), zero(k, NE, 2)
        s.J = zero(k, 12, 4)                                        # local scale of the turned face at every turn knot, minus 1: lids, gaze and mouth move by it
        s.yk, s.bk = torch.full((6,), 9., device=D), torch.full((6,), 5., device=D)          # head and body yaw per 5 degrees of the slider
        s.by = 0.                                                   # px the body goes up at BodyY 1; the head goes with it
        s.pit = torch.tensor([.9, .9, 0.], device=D)                                         # pitch per degree down, up, offset
        s.rh, s.rb, s.TH, s.TB = zero(17), zero(17), zero(17, 2), zero(17, 2)
        s.rh[7], s.rh[8], s.rb[8] = 9., 1., 1.6
        s._profile()
        s.prof = torch.ones(len(oc.heights), 4, device=D)            # yaw, roll, shift sideways, shift up and down
        s._hang()
        s._rows()
        s._line()
        s.fades = [oc[n]['fade'] for n in s.nm]

    # ---- set-up
    def _profile(s):
        """how much of the body turn, roll and shift reaches a given height; arms follow the shoulders"""
        y, k = s.L.rest[:, 1].clone(), torch.tensor(s.oc.heights, device=D, dtype=torch.float32)
        for i, n in enumerate(s.nm):                                # a long top falls straight from the waist: its hem goes with the waist, not with the legs below it
            v = slice(int(s.L.vo[i]), int(s.L.vo[i + 1]))
            if s.oc[n]['role'] == 'garment' and not s.oc[n]['block'] and s.oc.c.get('motion', 'stiff') == 'stiff':
                y[v] = y[v].clamp(max=s.oc.marks['waist'])
        i = (torch.searchsorted(k, y.contiguous(), right=True) - 1).clamp(0, len(k) - 2)
        f = ((y - k[i]) / (k[i + 1] - k[i])).clamp(0, 1)
        W = torch.zeros(len(y), len(k), device=D)
        W.scatter_(1, i[:, None], (1 - f)[:, None])
        W.scatter_(1, i[:, None] + 1, f[:, None])
        arm = torch.tensor([s.oc[n]['follow'] == 'arm' for n in s.nm], device=D)[s.L.vp]
        W[arm] = 0
        W[arm, 0] = 1
        o = s.oc.c.get('lower') or {}
        at = s.oc.marks['waist'] if o.get('level') is None else float(o['level'])
        hips = s.oc.hips()
        if hips:                                                    # belt, skirt and tail go as one piece: all of them take their share at the height of the belt
            j = int((torch.searchsorted(k, torch.tensor([at], device=D), right=True) - 1).clamp(0, len(k) - 2))
            g = float((at - k[j]) / (k[j + 1] - k[j]))
            hip = torch.tensor([n in hips for n in s.nm], device=D)[s.L.vp]
            W[hip] = 0
            W[hip, j], W[hip, j + 1] = 1 - g, g
        if s.oc.stand:                                              # legs know their own way for everything the body does (legs.py)
            W[torch.tensor([s.oc[n]['block'] and s.oc[n]['role'] == 'leg' for n in s.nm], device=D)[s.L.vp]] = 0
        s.pw = W

    def _hang(s):
        """parts that hang from one point: pivot in their box, own swing strength"""
        v = s.L.rest.cpu().numpy()
        piv, g = np.zeros((s.L.Nv, 2), np.float32), np.zeros(s.L.Nv, np.float32)
        for i, n in enumerate(s.nm):
            h = s.oc[n]['hang']
            if not h:
                continue
            a, b = int(s.L.vo[i]), int(s.L.vo[i + 1])
            lo, hi = v[a:b].min(0), v[a:b].max(0)
            fx = 1 - h[1] if side(n) == 'r' and base(n) + '.l' in s.L.ix else h[1]
            piv[a:b] = lo + np.array([fx, h[2]]) * (hi - lo)
            g[a:b] = h[0]
        s.dpiv, s.dg = torch.tensor(piv, device=D), torch.tensor(g, device=D)

    def _rows(s):
        """row table for the silhouette rule: rows of every wrapping part padded to one width"""
        T, wm = [], max(s.L.vw)
        for i, n in enumerate(s.nm):
            if s.oc[n]['wrap']:
                w, h = s.L.vw[i], s.L.vh[i]
                T.append(np.pad(np.arange(s.L.vo[i], s.L.vo[i + 1]).reshape(h, w), ((0, 0), (0, wm - w)), mode='edge'))
        if not T:
            T = [np.zeros((1, wm), int)]
        s.rows = torch.tensor(np.concatenate(T), device=D).long()
        s.rlen = s.L.rest[s.rows][..., 0]
        s.rlen = s.rlen - s.rlen[:, :1]
        r = s.rows.reshape(-1)
        first = torch.full((s.L.Nv,), -1, dtype=torch.long, device=D)
        first[r.flip(0)] = torch.arange(len(r) - 1, -1, -1, device=D)
        s.rhas = first >= 0
        s.rinv = first.clamp(min=0)

    def _line(s):
        """face contour layer: its rows follow the outermost painted point of the matching rows of the face"""
        L = s.L
        s.fl = None
        i = next((i for i, n in enumerate(s.nm) if s.oc[n]['line']), None)
        if i is None:
            return
        j = L.ix[s.oc[s.nm[i]]['line']]
        w, h = L.vw[j], L.vh[j]
        s.fl = torch.arange(int(L.vo[i]), int(L.vo[i + 1]), device=D).reshape(h, -1)
        s.fr = torch.arange(int(L.vo[j]), int(L.vo[j + 1]), device=D).reshape(h, w)
        (x, y), (W, H) = L.posi[j], L.szi[j]
        al = L.alp[0, y:y + H, x:x + W]
        m = al[torch.tensor(L.rv[j] * (H - 1), device=D).round().long()][:, torch.linspace(0, W - 1, w, device=D).round().long()] > .5
        m[:, w // 2] = True
        s.fp = m
        s.fe, s.fq, s.fi = None, (-1.1, .9), None
        if (s.oc[s.nm[i]].get('cut') or {}).get('strip'):           # ink that lies on the painted edge itself, not on the outermost mesh point
            s.fq, st = (-1.75, .25), L.st[int(L.vo[j]):int(L.vo[j + 1])].cpu().numpy().reshape(h, w, 2)
            a_, o = (al > .5).cpu().numpy(), []
            for r in range(h):
                c = np.nonzero(a_[min(int(st[r, 0, 1] * H), H - 1)])[0]
                o.append([np.interp((c[0] + .5) / W, st[r, :, 0], np.arange(w)), np.interp((c[-1] + .5) / W, st[r, :, 0], np.arange(w))] if len(c) else [w // 2, w // 2])
            s.fe = torch.tensor(np.clip(o, 0, w - 1.001), device=D, dtype=torch.float32)
            v = [q for i, n in enumerate(s.nm) if s.oc[n]['role'] in WITHIN for q in range(int(L.vo[i]), int(L.vo[i + 1]))]
            s.fi = torch.tensor(v, device=D) if v else None
            s.fw = [(int(s.L.vo[i]), int(s.L.vh[i]), int(s.L.vw[i])) for i, n in enumerate(s.nm) if s.oc[n]['role'] in WITHIN]

    # ---- pieces of the formula
    def full(s, a):
        return a[s.src]

    def feat(s, t):
        X, BX, Y, Z, BZ = t['AngleX'] / 30, t['BodyX'], t['AngleY'] / 10, t['AngleZ'] / 10, t['BodyZ'] / .3
        return torch.stack([X, BX, X ** 2, X ** 3, BX ** 2, Y, Y ** 2, Z, BZ, Z ** 2, X * Y, X * Z, Y * Z, BX * BZ, t['Breath'], t['Arm'], torch.ones_like(X)], 1)

    @staticmethod
    def yaw(X, k):
        c = torch.cat([k.new_zeros(1), torch.cumsum(k, 0)])
        a = X.abs().clamp(max=30. - 1e-3)
        i = (a / 5).long()
        return torch.sign(X) * (c[i] + (c[i + 1] - c[i]) * (a / 5 - i)) * math.pi / 180

    def pose(s, t):
        nu = t['nu'] if t.get('nu') is not None else torch.zeros(len(t['AngleX']), 9, device=D)
        rd, f, Y = math.pi / 180, s.feat(t), t['AngleY']
        TH = f @ s.TH + nu[:, 1:3]
        TB = f @ s.TB + nu[:, 4:6]
        if 'HX' in t:
            TH = TH + torch.stack([t['HX'], t['HY']], 1)
        if 'BodyY' in t and s.by:
            up = torch.stack([torch.zeros_like(Y), -s.by * t['BodyY']], 1)
            TH, TB = TH + up, TB + up
        return dict(a=s.yaw(t['AngleX'], s.yk), b=s.yaw(t['BodyX'] * 30, s.bk), ph=torch.where(Y < 0, s.pit[0] * Y, s.pit[1] * Y) * rd + s.pit[2] * rd,
                    ro=(f @ s.rh + nu[:, 0]) * rd, rb=(f @ s.rb + nu[:, 3]) * rd, TH=TH, TB=TB)

    @staticmethod
    def corr(t):
        """slider readings with their reading error removed (clips only)"""
        n = t.get('nu')
        return t if n is None else {**t, 'AngleX': t['AngleX'] + n[:, 6], 'AngleY': t['AngleY'] + n[:, 7], 'BodyX': t['BodyX'] + n[:, 8] / 30}

    def sides(s, t):
        """values of all sway channels for the left and the right half; 'ArmL'/'ArmR' style values replace the common one"""
        o, z = [], torch.zeros_like(t['AngleX'])
        one = lambda k, q: t[k + q] if t.get(k + q) is not None else t.get(k, z)
        for q in 'LR':
            o.append(torch.stack([one(k.split('*')[0], q) * one(k.split('*')[1], q) if '*' in k else one(k, q) for k in s.sw], 1))
        lt = t['lat'] if t.get('lat') is not None else torch.zeros(len(t['AngleX']), 2, KL, device=D)
        return torch.cat([o[0], lt[:, 0]], 1), torch.cat([o[1], lt[:, 1]], 1)

    def offs(s, t):
        """sway of every vertex: in the part's own space (gaze, brow) and in turned space (hair, breath, arm, hidden tracks)"""
        wl, wr = s.sides(t)
        Sf = s.full(s.S * s.smask[..., None])
        r, own, ax, ay, out = (s.sg < 0)[None], s.right[None], Sf[..., 0], Sf[..., 1], []
        for m in (s.loc, 1 - s.loc):
            out.append(torch.stack([torch.where(r, (wr * -s.ev * m) @ ax.T, torch.where(own, (wr * m) @ ax.T, (wl * m) @ ax.T)),
                                    torch.where(r, (wr * s.ev * m) @ ay.T, torch.where(own, (wr * m) @ ay.T, (wl * m) @ ay.T))], -1))
        if t.get('Skirt') is not None:
            out[1] = out[1] + t['Skirt'][:, None, None] * s.full(s.Sk)[None] * torch.stack([torch.ones_like(s.sg), s.sg], 1)[None]
        if t.get('Dangle') is not None:
            a = t['Dangle'][:, None] * s.dg[None]
            u, c, n = s.L.rest - s.dpiv, torch.cos(a), torch.sin(a)
            out[0] = out[0] + torch.stack([u[:, 0] * (c - 1) + u[:, 1] * n, -u[:, 0] * n + u[:, 1] * (c - 1)], -1)
        return out

    def efeat(s, t, e):
        """weights of the expression keys for one eye opening"""
        sm, z = t['Smile'], torch.zeros_like(e)
        e_ = e.clamp(0, .9999)
        i = torch.searchsorted(EK, e_.contiguous(), right=True) - 1
        f = (e_ - EK[i]) / (EK[i + 1] - EK[i])
        h = torch.zeros(len(e), 7, device=D)
        h.scatter_(1, i[:, None], (1 - f)[:, None])
        h.scatter_(1, i[:, None] + 1, f[:, None])
        g = lambda k, v=1.: t[k] / v if k in t else z
        grid = grid_feat(*mouth_fo(t))
        if s.rounds:                                                # U and O are shapes of their own: they take the place of form and opening
            grid = grid * (1 - g('U', VS) - g('O', VS)).clamp(0, 1)[:, None]
        return torch.cat([h[:, :6] * (1 - sm)[:, None], (sm * (1 - e))[:, None], g('Wide')[:, None], grid,
                          torch.stack([g('U', VS), g('O', VS), g('Pout'), g('Secret'), g('Puff', .65), sm, sm * e], 1)], 1)

    def express(s, t):
        El, Er = s.efeat(t, t['EyeL']), s.efeat(t, t['EyeR'])
        X, own = s.full(s.Ex * s.emask[..., None]), s.right[None]
        return torch.stack([torch.where(own, Er @ X[..., 0].T, El @ X[..., 0].T) * s.sg[None], torch.where(own, Er @ X[..., 1].T, El @ X[..., 1].T)], -1)

    def scaled(s, t, e):
        """lid, gaze and mouth offsets in the measure of the turned face: 2 x 2 matrix per vertex at every turn knot"""
        if not s.J.any():
            return e
        J, r, h = s.full(s.J), (s.sg < 0)[:, None, None], hats(t['AngleX'])
        J = torch.where(r, J.flip(1) * torch.tensor([1., -1., -1., 1.], device=D), J)
        m = torch.einsum('bs,vsk->bvk', torch.cat([h[:, :6], h[:, 7:]], 1), J)      # poses, turn knots
        return e + torch.stack([m[..., 0] * e[..., 0] + m[..., 1] * e[..., 1], m[..., 2] * e[..., 0] + m[..., 3] * e[..., 1]], -1)

    def nod(s, t):
        """nod keyforms: straight ramps down and up from level, each at five turn angles (only for numbers read from clips)"""
        if s.stiff:
            return 0.
        g = nodfeat(t)
        m, R_, r = nodflip(g), s.full(s.Ry), (s.sg < 0)[None]
        return torch.stack([torch.where(r, -m @ R_[..., 0].T, g @ R_[..., 0].T), torch.where(r, m @ R_[..., 1].T, g @ R_[..., 1].T)], -1) * s.head[None, :, None]

    def residual(s, t):
        """turn keyforms: head parts by head angle, body parts by body angle; the neck lies between both and takes its share of each"""
        R_, r, o = s.full(s.Rk), (s.sg < 0)[None], []
        for X in (t['AngleX'], t['BodyX'] * 30):
            h = hats(X)
            hl = torch.cat([h[:, :6], h[:, 7:]], 1)
            hr = hl.flip(1)
            o.append(torch.stack([torch.where(r, -(hr @ R_[..., 0].T), hl @ R_[..., 0].T), torch.where(r, hr @ R_[..., 1].T, hl @ R_[..., 1].T)], -1))
        if s.stiff:
            return o[0] * s.head[None, :, None] + o[1] * (1 - s.head)[None, :, None]
        return torch.where((s.head > 0)[None, :, None], o[0], o[1])

    def silhouette(s, x, a, eps=.03):
        """surface that turns away stays on the outline instead of folding back"""
        v = x[:, s.rows] - eps * s.rlen[None]
        up, dn = torch.cummax(v, 2).values, torch.cummin(v.flip(2), 2).values.flip(2)
        y = (torch.where((a > 0)[:, None, None], up, dn) + eps * s.rlen[None]).reshape(len(x), -1)[:, s.rinv]
        return torch.where(s.rhas[None], y, x)

    @staticmethod
    def fold(X, Y, sg, eps=.012, soft=4.):
        w = X.shape[2]
        l = eps * torch.arange(w, device=D)[None, None]
        r = lambda v: torch.where(sg > 0, v, v.flip(2))             # columns from the near side to the far side
        v = r(X) * sg - l
        q, m, k = r(Y), v[..., 0], r(Y)[..., 0]
        M, H = [m], [k]
        for i in range(1, w):                                       # height of the outermost point so far; two points of the same reach hand over little by little
            k = k + (q[..., i] - k) * ((v[..., i] - m) / .5).clamp(0, 1)
            m = torch.maximum(m, v[..., i])
            M.append(m)
            H.append(k)
        m, k = torch.stack(M, 2), torch.stack(H, 2)
        c = ((m - v) / soft).clamp(0, 1)
        c = c * c * (3 - 2 * c)
        return r((m + l) * sg), r(q * (1 - c) + k * c)

    def contour(s, x, y, a):
        """contour rows glued to the far outline of the face, in turned space"""
        if s.fl is None:
            return x, y
        X, Y, sg = x[:, s.fr], y[:, s.fr], torch.sign(a)[:, None, None]
        sg = torch.where(sg == 0, 1., sg)
        if s.fe is not None:                                        # what has turned away folds up on the outline (views.edge does it for the keyforms, this for turn and nod together)
            X, Y = s.fold(X, Y, sg)
            x, y = x.clone(), y.clone()
            x[:, s.fr], y[:, s.fr] = X, Y
        # outermost point of the row; points closer than a fraction of a px share the place, so the line never jumps
        on = s.fp[None].expand(len(X), -1, -1)
        if s.fe is not None:
            i = s.fe.long()
            f, g = (s.fe - i)[None], lambda v: torch.stack([v[:, torch.arange(len(i), device=D), i[:, e] + d] for e in (0, 1) for d in (0, 1)], 2)
            x4, y4 = g(X), g(Y)
            X = torch.cat([X, x4[..., [0, 2]] * (1 - f) + x4[..., [1, 3]] * f], 2)
            Y = torch.cat([Y, y4[..., [0, 2]] * (1 - f) + y4[..., [1, 3]] * f], 2)
            on = torch.cat([on, torch.ones_like(on[..., :2])], 2)
        nx, ny = torch.ones_like(X[..., :1]), torch.zeros_like(X[..., :1])
        for _ in range(1 if s.fe is None else 2):                   # second time outermost across the outline itself: where it runs aslant, a row reaches past its most sideways point
            w = torch.softmax(torch.where(on, (X * nx + Y * ny) * sg, -1e9) / s.tie, 2)
            ex, ey = (X * w).sum(2), (Y * w).sum(2)
            tx = F.pad(ex[:, 2:] - ex[:, :-2], (1, 1), mode='replicate')
            ty = F.pad(ey[:, 2:] - ey[:, :-2], (1, 1), mode='replicate')
            ty = torch.maximum(ty, .3 * tx.abs())                   # the outline always runs downwards: where rows crowd together, their order must not turn the outside to the inside
            n = torch.sqrt(tx ** 2 + ty ** 2).clamp(min=1e-3)
            nx, ny = (ty / n)[..., None], (-tx / n)[..., None]
        q = torch.linspace(*s.fq, s.fl.shape[1], device=D) * sg
        x, y = x.clone(), y.clone()
        x[:, s.fl] = ex[..., None] + (ty / n)[..., None] * q
        y[:, s.fl] = ey[..., None] + (-tx / n)[..., None] * q
        if s.fi is not None:                                        # an opening mouth grows downwards, where the profile runs back: it stays inside the outline of the face
            for v0, h, w in s.fw:                                   # its far half has gone round the edge: it ends at its outermost point instead of folding back over the near half
                a_, b_ = s.fold(x[:, v0:v0 + h * w].reshape(-1, h, w), y[:, v0:v0 + h * w].reshape(-1, h, w), sg)
                x[:, v0:v0 + h * w], y[:, v0:v0 + h * w] = a_.reshape(-1, h * w), b_.reshape(-1, h * w)
            g, u = torch.cummax(ey + 1e-3 * torch.arange(ey.shape[1], device=D), 1)[0], y[:, s.fi]
            i = torch.searchsorted(g.contiguous(), u.contiguous()).clamp(1, g.shape[1] - 1)
            f = ((u - g.gather(1, i - 1)) / (g.gather(1, i) - g.gather(1, i - 1)).clamp(min=1e-3)).clamp(0, 1)
            e, k = (ex.gather(1, i - 1) * (1 - f) + ex.gather(1, i) * f) * sg[..., 0] - EDGE[0], x[:, s.fi] * sg[..., 0]
            x[:, s.fi] = torch.where(e - k < EDGE[1], e - EDGE[1] * torch.exp(((e - k) / EDGE[1] - 1).clamp(-40, 0)), k) * sg[..., 0]
        return x, y

    def __call__(s, t):
        """controls -> places of all vertices (B, Nv, 2) in canonical px"""
        t = s.corr(t)
        d = s.full(s.d0) * torch.stack([s.sg, torch.ones_like(s.sg)], 1)
        o1, o2 = s.offs(t)
        return s.place((s.L.rest + d)[None] + s.scaled(t, o1 + s.express(t)), s.full(s.z)[None], s.pose(t), s.residual(t) + s.nod(t) + o2)

    def place(s, p, zz, q, rs):
        a, b, ph, ro, rb = [q[k][:, None] for k in ('a', 'b', 'ph', 'ro', 'rb')]
        u, v, h, w3 = p[..., 0] - s.cx, p[..., 1] - s.hy, s.head[None], (s.pw @ s.prof)[None]
        b, rb, wt, wy = b * w3[..., 0], rb * w3[..., 1], w3[..., 2], w3[..., 3]
        x1, z1 = u * torch.cos(a) + zz * torch.sin(a), -u * torch.sin(a) + zz * torch.cos(a)
        if s.stiff:                                                 # nod about the head's own axis, before the turn: a solid piece, seen from any side
            y1 = v * (1 - (1 - torch.cos(ph)) * torch.sin(a) ** 2) - zz * torch.sin(ph)      # from the front the round top keeps its height: what sinks away is replaced from behind
            x1 = x1 + (zz * (torch.cos(ph) - 1) + v * torch.sin(ph)) * torch.sin(a)
        x2 = u * torch.cos(b) + zz * torch.sin(b)
        xx = x1 * h + x2 * (1 - h)
        dx = s.silhouette(xx, q['a']) + rs[..., 0] - xx
        x1, x2 = x1 + dx, x2 + dx
        y1 = (y1 if s.stiff else v * torch.cos(ph) - z1 * torch.sin(ph)) + (s.hy - s.ny) + rs[..., 1]
        x1, y1 = s.contour(x1, y1, q['a'])
        hx = x1 * torch.cos(ro) - y1 * torch.sin(ro) + s.cx + q['TH'][:, :1]
        hy = x1 * torch.sin(ro) + y1 * torch.cos(ro) + s.ny + q['TH'][:, 1:]
        w = p[..., 1] - s.ny + rs[..., 1]
        bx = x2 * torch.cos(rb) - w * torch.sin(rb) + s.cx + q['TB'][:, :1] * wt
        by = x2 * torch.sin(rb) + w * torch.cos(rb) + s.ny + q['TB'][:, 1:] * wy
        return torch.stack([hx * h + bx * (1 - h), hy * h + by * (1 - h)], -1)

    def channels(s, t):
        """values the opacity curves are written against"""
        X, z = t['AngleX'], torch.zeros_like(t['AngleX'])
        f, o = mouth_fo(t)
        uo = torch.maximum(t.get('U', z), t.get('O', z)) / VS
        op = ((torch.maximum(o, uo) - .02) / .07).clamp(min=0)     # 1: the lips are apart, 4: a third open (tongue and teeth come in between)
        cre = lambda e: ((e - .08) / .45).clamp(0, 1) * (1 - t['Smile']) + t['Smile'] * (.3 + .7 * e)
        return dict(turn=X, aturn=X.abs(), bturn=30 * t['BodyX'], open=op, pout=((-f - .5) / .35).clamp(0, 1) * (1 - op).clamp(0, 1) * (1 - uo).clamp(0, 1),
                    far=dict(l=-X, r=X), eye=dict(l=t['EyeL'], r=t['EyeR']), crease=dict(l=cre(t['EyeL']), r=cre(t['EyeR'])),
                    smile=t['Smile'], wide=t.get('Wide', z), nod=t['AngleY'], **{k: t[k] if k in t else z + float(v['default']) for k, v in s.L.oc.shows.items()})

    def opac(s, t):
        """opacity of every part (B, N)"""
        c, o = s.channels(t), torch.ones(len(t['AngleX']), s.L.N, device=D)
        for i, n in enumerate(s.nm):
            for k, p in s.fades[i]:
                v = c[k]
                o[:, i] = o[:, i] * pl(p, v[side(n) or 'l'] if isinstance(v, dict) else v)
        return o

    # ---- files
    def slices(s):
        """part with own numbers -> (slice into the free vertices, columns, rows)"""
        o, k = {}, 0
        for i in s.free:
            w, h = s.L.vw[i], s.L.vh[i]
            o[s.nm[i]] = (slice(k, k + w * h), w, h)
            k += w * h
        return o

    def save(s, f):
        o = {'g|' + k: getattr(s, k).cpu().numpy() for k in GLOBAL}
        o['sway'] = np.array(s.sw)
        for n, (sl, w, h) in s.slices().items():
            o['m|' + n] = np.array([w, h])
            for k in PER_VERTEX:
                o[f'p|{n}|{k}'] = getattr(s, k)[sl].cpu().numpy()
        np.savez_compressed(f, **o)

    def load(s, f, skip=(), verbose=True):
        """numbers of the same or of another mesh density; parts the file does not know keep their start values"""
        o = np.load(f, allow_pickle=False)
        for k in GLOBAL:
            if 'g|' + k in o:
                v = wide(o['g|' + k]) if k == 'prof' else o['g|' + k]
                if tuple(v.shape) == tuple(getattr(s, k).shape):
                    getattr(s, k).copy_(torch.tensor(v, device=D))
        have, miss = [str(q) for q in o['sway']], []
        ch = [have.index(q) if q in have else -1 for q in s.sw] + [len(have) + q for q in range(KL)]
        for n, (sl, w, h) in s.slices().items():
            if 'm|' + n not in o or n in skip:
                miss.append(n)
                continue
            w0, h0 = [int(q) for q in o['m|' + n]]
            for k in PER_VERTEX:
                if f'p|{n}|{k}' not in o:
                    continue
                v = torch.tensor(o[f'p|{n}|{k}'], device=D).float()
                if k == 'S':
                    v = torch.stack([v[:, q] if q >= 0 else torch.zeros_like(v[:, 0]) for q in ch], 1)
                if (w0, h0) != (w, h):
                    v = resample(v, w0, h0, w, h)
                getattr(s, k)[sl] = v
        if miss and verbose:
            print('parts without saved numbers:', ', '.join(miss))
        return miss


def wide(p):
    """shares per height of older files: up and down went with the share sideways"""
    p = np.asarray(p, float)
    return p if p.shape[1] == 4 else np.concatenate([p, p[:, 2:3]], 1)


def resample(v, w0, h0, w, h):
    """numbers on a w0 x h0 mesh moved to a w x h mesh"""
    x = v.reshape(h0, w0, -1).permute(2, 0, 1)[None]
    return F.interpolate(x, (h, w), mode='bilinear', align_corners=True)[0].permute(1, 2, 0).reshape(w * h, *v.shape[1:])


class Order:
    """drawing order by head angle: far pigtails behind everything, far locks behind the face from their own angle on"""

    def __init__(s, L):
        oc, n = L.oc, L.names
        A = [oc[q] for q in n]
        o = oc.c.get('order', {})
        face = o.get('behind') or next((q for q in n if oc[q]['role'] == 'face'), n[0])
        f = n.index(face)
        cur = list(range(len(n)))
        far_ = any(a['far'] for a in A)
        th = sorted(({float(o.get('first', 5. / oc.span[0]))} if far_ else set()) | {float(a['switch']) for a in A if a['switch'] is not None}) or [999.]
        s.lists, s.th = [cur], torch.tensor(th, device=D)
        for sd in 'lr':
            for g in sorted({a['under'] for a in A if a['under']}):
                g_ = [i for i in cur if A[i]['under'] == g and side(n[i]) == sd]
                rest = [i for i in cur if i not in g_]
                k = next((k for k, i in enumerate(rest) if A[i]['under'] == g), None)
                if g_ and k is not None:
                    cur = rest[:k] + g_ + rest[k:]
            a = [i for i in cur if A[i]['far'] and side(n[i]) == sd]
            b = [i for i in cur if i not in set(a)]
            for v in th:
                c = [i for i in b if side(n[i]) == sd and A[i]['switch'] is not None and A[i]['switch'] <= v]
                r = [i for i in b if i not in set(c)]
                k = r.index(f)
                s.lists.append(a + r[:k] + c + r[k:])
        z = torch.zeros(len(s.lists), len(n), dtype=torch.long, device=D)
        for q, l in enumerate(s.lists):
            z[q, torch.tensor(l, device=D)] = torch.arange(len(n), device=D)
        s.z = z

    def __call__(s, t):
        X = t['AngleX']
        k = (X.abs()[:, None] > s.th[None]).sum(1)
        return s.z[torch.where(k == 0, 0, k + torch.where(X > 0, len(s.th), 0))]


def picture(L, R, O, t, size, k=1., off=(0., 0.), bg=1., level=0, tex=None, act=None, places=None, want=False):
    """one call from controls to pictures: size (H, W) in output px, k output px per canonical px, off places canonical (0, 0)"""
    P = (R(t) if places is None else places) * k + torch.tensor(off, device=D, dtype=torch.float32) + torch.tensor([.0137, .0093], device=D)     # no pixel centre exactly on a mesh line
    a = None if act is None else torch.as_tensor(act, device=D)[None].expand(len(P), -1)
    return render(L, L.tex(levels=level + 1) if tex is None else tex, P, size[0], size[1], z=O(t), op=R.opac(t), bg=bg, level=level, k=k, turn=t['AngleX'], act=a, want=want)
