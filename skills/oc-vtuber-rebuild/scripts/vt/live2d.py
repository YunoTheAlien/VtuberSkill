"""Live2D model for VTube Studio out of the layered rig (references/live2d.md).

How the file is built:
  HeadRoll   rotation at the neck: tilt and shift of the head. Every head layer hangs on it and has its own keys for turn, nod and swing
  Eye, Brow   warps under HeadRoll, one per layer: the turned face as a lattice. Their layers are flat and only have keys for lids, gaze and mood
  Mouth      keys for turn, nod and speech together: a mouth that turns away folds up on the face contour, which no lattice can follow
  BodyRoll   warp over the upper body: lean, stretch, breath. HipsRoll, LegsRoll, TailRoll: the same for belt and skirt, legs, tail, which lie over each
             other on the screen but do not move alike. ArmRoll: rotation for the arms, which go with the shoulders
  neck       between head and body: keys for all angles
Keys are chosen per layer: as few as keep every vertex within `tol` px of the rig. One texture area per layer, nothing is merged.

Live2D names the sides of the CHARACTER: its L is the viewer's right half, '.r' here. All names below are without the prefix "Param"."""
import itertools, json, math
from types import SimpleNamespace
import numpy as np
import torch
from .config import base, side
from .rig import Rig, Order, rest_pose, pl, KL, EK, GLOBAL, PER_VERTEX, WITHIN
from .render import D, Layers
from .moc3 import Moc, local, lattice, DOUBLE
from . import sway

UP, DOWN, TILT = 17., 20., 30.                                      # own nod and tilt at the ends of AngleY and AngleZ
SWING, GAZE, BROW = 1.5, 1.4, 1.2                                   # own value at parameter 1
HAIR = dict(HairFront='HairFront', HairSide='HairSide', Twin='HairBack')
LETTER = {'l': 'R', 'r': 'L', '': 'R'}                              # own half -> letter of Live2D
HEADTURN = ('turn', 'aturn', 'far', 'nod')                          # opacity channels that go with the angles of the head
CLASS = dict(eye='Eye', brow='Brow', mouth='Mouth')
YS = [-30, -20, -10, 0, 10, 20, 30]


def narrow(L, R, names):
    """the rig of a few layers alone: fast for many poses"""
    more = {L.names[k] for k in _sources(L, names)} | set(names)
    names = [n for n in L.names if n in more]
    i = [L.ix[n] for n in names]
    v = torch.tensor(np.concatenate([np.arange(L.vo[k], L.vo[k + 1]) for k in i]), device=D)
    z = [int(L.vo[k + 1] - L.vo[k]) for k in i]
    l = SimpleNamespace(oc=L.oc, names=names, ix={n: k for k, n in enumerate(names)}, N=len(names), Nv=len(v), vw=[L.vw[k] for k in i], vh=[L.vh[k] for k in i],
                        vo=np.concatenate([[0], np.cumsum(z)]).astype(int), vp=torch.tensor(np.repeat(np.arange(len(z)), z), device=D), rest=L.rest[v], st=L.st[v], z0={},
                        posi=[L.posi[k] for k in i], szi=[L.szi[k] for k in i], rv=[L.rv[k] for k in i], alp=L.alp)
    r = Rig(l)
    for k in GLOBAL:
        setattr(r, k, getattr(R, k).clone())
    a = R.slices()
    for n, (sl, w, h) in r.slices().items():
        for k in PER_VERTEX:
            getattr(r, k)[sl] = getattr(R, k)[a[n][0]]
    return r


def _sources(L, names):
    """layers whose numbers are used by others (left halves of mirrored pairs, what a glint rides on, the face contour that holds the mouth)"""
    o = set()
    if any(L.oc[n]['role'] in WITHIN for n in names):
        for i, n in enumerate(L.names):
            if L.oc[n]['line']:
                o |= {i, L.ix[L.oc[n]['line']]}
    for n in names:
        q = L.oc[n]['ride']
        for m in ((f'{q}.{side(n)}', q) if q else (base(n) + '.l',)):
            if m in L.ix:
                o.add(L.ix[m])
                q = L.oc[m]['ride']
                if q or side(m) == 'r':
                    o |= _sources(L, [m])
                break
    return o


def pick_keys(x, P, must, tol):
    """indices of the fewest samples x whose straight connections stay within tol of all samples P (len(x), ...)"""
    P = np.asarray(P, np.float64).reshape(len(x), -1)
    k = sorted(set(must))
    while True:
        worst, at = tol, None
        for a, b in zip(k, k[1:]):
            if b - a > 1:
                f = ((x[a + 1:b] - x[a]) / (x[b] - x[a]))[:, None]
                e = np.abs(P[a] * (1 - f) + P[b] * f - P[a + 1:b]).max(1)
                j = int(e.argmax())
                if e[j] > worst:
                    worst, at = e[j], a + 1 + j
        if at is None:
            return k
        k = sorted(k + [at])


def whole(axes, G, name='AngleX', ends=(-30., 30.)):
    """keys up to both ends of the parameter: outside its keys the runtime does not work out an object at all and shows what it had before"""
    i, k = list(axes).index(name), list(axes[name])
    lo, hi = [0] * (k[0] > ends[0] + 1e-6), [len(k) - 1] * (k[-1] < ends[1] - 1e-6)
    axes[name] = [ends[0]] * len(lo) + k + [ends[1]] * len(hi)
    return [np.take(g, lo + list(range(len(k))) + hi, i) for g in G]


# ---------------------------------------------------------------------------------------------------- lattices
def weights(q, cols, rows):
    """share of every lattice point at places q (0..1)"""
    u, v = q[:, 0] * cols, q[:, 1] * rows
    i, j = np.clip(u.astype(int), 0, cols - 1), np.clip(v.astype(int), 0, rows - 1)
    f, g, r, a = u - i, v - j, np.arange(len(q)), None
    a, B = j * (cols + 1) + i, np.zeros((len(q), (cols + 1) * (rows + 1)))
    B[r, a], B[r, a + 1], B[r, a + cols + 1], B[r, a + cols + 2] = (1 - f) * (1 - g), f * (1 - g), (1 - f) * g, f * g
    return B


def stiff(cols, rows):
    """second differences: a lattice without data goes on straight"""
    n, o = (cols + 1) * (rows + 1), []
    at = lambda i, j: j * (cols + 1) + i
    for j in range(rows + 1):
        for i in range(cols + 1):
            for l in (((i - 1, j), (i, j), (i + 1, j)), ((i, j - 1), (i, j), (i, j + 1))):
                if 0 <= l[0][0] and l[2][0] <= cols and 0 <= l[0][1] and l[2][1] <= rows:
                    r = np.zeros(n)
                    r[at(*l[0])], r[at(*l[1])], r[at(*l[2])] = 1, -2, 1
                    o.append(r)
            if i < cols and j < rows:
                r = np.zeros(n)
                r[at(i, j)], r[at(i + 1, j)], r[at(i, j + 1)], r[at(i + 1, j + 1)] = .5, -.5, -.5, .5
                o.append(r)
    return np.array(o)


def fit_lattice(q, T, cols, rows, w=None, lam=.01):
    """lattice points (k, points, 2) that bring places q (n, 2) to the targets T (k, n, 2) -> points, largest distance left"""
    B, S = weights(q, cols, rows), stiff(cols, rows)
    w = np.ones(len(q)) if w is None else np.asarray(w, float)
    A = (B * w[:, None]).T @ B + lam * w.sum() / B.shape[1] * S.T @ S + 1e-9 * np.eye(B.shape[1])
    T = np.asarray(T, np.float64)
    X = np.linalg.solve(A, np.einsum('np,n,knc->kpc', B, w, T).transpose(1, 0, 2).reshape(B.shape[1], -1)).reshape(B.shape[1], len(T), 2).transpose(1, 0, 2)
    return X, float(np.abs(np.einsum('np,kpc->knc', B, X) - T)[:, w > .5].max(initial=0))


# ---------------------------------------------------------------------------------------------------- texture pages
def skyline(sizes, W, pad):
    """places of boxes on as few pages of W x W as possible -> [(page, x, y)]"""
    o, pages = [None] * len(sizes), []
    for i in sorted(range(len(sizes)), key=lambda i: (-max(sizes[i]), -min(sizes[i]))):
        w, h = sizes[i][0] + 2 * pad, sizes[i][1] + 2 * pad
        if max(w, h) > W:
            raise ValueError(f'a layer of {sizes[i]} texels does not fit on a page of {W}')
        for p in itertools.count():
            if p == len(pages):
                pages.append(np.zeros(W, int))
            s = pages[p]
            m = np.array([s[x:x + w].max() for x in range(0, W - w + 1, 4)])
            x = int(m.argmin())
            if m[x] + h <= W:
                o[i], s[x * 4:x * 4 + w] = (p, x * 4 + pad, int(m[x]) + pad), m[x] + h
                break
    return o, len(pages)


class Exporter:
    def __init__(s, oc, P, L, R, O, tol=.25, page=4096, body_texels=2):
        s.oc, s.P, s.L, s.R, s.O, s.tol, s.page, s.body_texels = oc, P, L, R, O, tol, page, body_texels
        s.names = list(L.names)
        s.u = oc.unit
        t = L.tri.cpu().numpy()
        tp = L.tp.cpu().numpy()
        s.tri, s.use = {}, {}
        for i, n in enumerate(s.names):
            q = t[tp == i]
            if not len(q):
                continue
            s.use[n], j = np.unique(q, return_inverse=True)
            s.tri[n] = j.reshape(-1, 3)
        s.names = [n for n in s.names if n in s.tri]
        s.no = {n: i for i, n in enumerate(s.names)}
        s.mask = {}
        for n in s.names:
            c = int(L.clip[L.ix[n]])
            if c >= 0 and L.names[c] in s.no:
                s.mask[n] = L.names[c]
        s.masks = set(s.mask.values())
        # what the clips of the template character add to the body when only the head moves is left out
        s.R = R = narrow(L, R, s.names)
        for q in (R.rb, R.TB):
            for i in (0, 2, 3, 5, 6, 7, 9, 10, 11, 12, 15):
                q[i] = 0
        for q in (R.rh, R.TH):
            q[15] = 0
        s.lift = 0. if R.by else .085 * s.u                         # stretch of the body at BodyAngleY 10, when the rig has no way up and down of its own
        s._channels()
        s._params()

    # ---- parameters
    def _channels(s):
        """own swing channel -> [(name, own value at 1)]; the letter of the side is added per layer"""
        R, oc = s.R, s.oc
        used = (R.S * R.smask[..., None]).abs().amax((0, 2)).cpu().numpy() > .05
        s.sides, s.ch = {q['n']: bool(q.get('sides')) for q in oc.extra}, {}
        for i, q in enumerate(R.sw):
            if q in ('Breath', 'BallX', 'BallY', 'BrowY', 'BodyZ', 'BodyY') or '*' in q or not used[i]:
                continue
            if q in s.sides:                                        # one parameter for motions and hotkeys, one for the physics
                s.ch[i] = [(q, 1.), (q + 'Swing', SWING)]
            else:
                s.ch[i] = [(HAIR.get(q, q), SWING)]
        tips = {**{t: HAIR[c] + 'Tip' for c, t in sway.GROUP.values()}, 4: 'SkirtFold', 5: 'Leg'}
        for j in range(KL):
            if used[len(R.sw) + j]:
                s.ch[len(R.sw) + j] = [(tips.get(j, f'Sway{j}'), SWING)]
        s.skirt, s.dangle = float(R.Sk.abs().max()) > .05, float(R.dg.abs().max()) > 0

    def two(s, i):
        """does channel i have a value for each side"""
        q = s.R.sw[i] if i < len(s.R.sw) else ''
        return s.sides.get(q, True)

    def _params(s):
        p = [('AngleX', -30, 30, 0, 'Head', 'Head turn'), ('AngleY', -30, 30, 0, 'Head', 'Head nod'), ('AngleZ', -30, 30, 0, 'Head', 'Head tilt'),
             ('BodyAngleX', -10, 10, 0, 'Body', 'Body turn'), ('BodyAngleY', -10, 10, 0, 'Body', 'Body stretch'), ('BodyAngleZ', -10, 10, 0, 'Body', 'Body lean'), ('Breath', 0, 1, 0, 'Body', 'Breath')]
        for e, l in (('L', 'left'), ('R', 'right')):
            p += [(f'Eye{e}Open', 0, 1.2, 1, 'Eyes', f'Eye open {l}'), (f'Eye{e}Smile', 0, 1, 0, 'Eyes', f'Eye smile {l}')]
        p += [('EyeBallX', -1, 1, 0, 'Eyes', 'Gaze left/right'), ('EyeBallY', -1, 1, 0, 'Eyes', 'Gaze up/down')]
        for e, l in (('L', 'left'), ('R', 'right')):
            p += [(f'Brow{e}Y', -1, 1, 0, 'Brows', f'Brow height {l}'), (f'Brow{e}Angle', -1, 1, 0, 'Brows', f'Brow angle {l} (- angry, + worried)')]
        p += [('MouthForm', -1, 1, 0, 'Mouth', 'Mouth form (- sad, + smile)'), ('MouthOpenY', 0, 1, 0, 'Mouth', 'Mouth open'), ('MouthU', 0, 1, 0, 'Mouth', 'Mouth U'), ('MouthO', 0, 1, 0, 'Mouth', 'Mouth O'),
              ('MouthX', -1, 1, 0, 'Mouth', 'Mouth left/right')]
        k = [i for i, n in enumerate(s.names) if s.oc[n]['expr'] and s.oc[n]['expr'][0] != 'mouth']
        ex = (s.R.Ex * s.R.emask[..., None])
        own = torch.zeros(s.R.L.N, 3, device=D).index_reduce(0, s.R.L.vp[s.R.fv], ex[:, [18, 19, 20]].abs().amax(2), 'amax')
        for i, (n, l) in enumerate((('Pout', 'Mood: pout, eyes and brows'), ('Secret', 'Mood: secret, eyes and brows'), ('Puff', 'Mood: puffed cheeks, eyes and brows'))):
            if len(k) and float(own[k, i].max()) > .3:
                p.append((n, 0, 1, 0, 'Moods', l))
        p += [(k, 0, 1, float(v['default']), 'Moods', v['label']) for k, v in s.oc.shows.items()]
        hair = dict(HairFront='Front hair', HairSide='Side hair', HairBack='Back hair', HairFrontTip='Front hair, tips', HairSideTip='Side hair, tips', HairBackTip='Back hair, tips', Arm='Arm', SkirtFold='Skirt folds', Leg='Knee')
        for i, l in s.ch.items():
            for n, _ in l:
                ex = next((q for q in s.oc.extra if n in (q['n'], q['n'] + 'Swing')), None)
                t = ex.get('label', ex['n']) + (' (swing)' if n.endswith('Swing') else '') if ex else hair.get(n, n)
                g = 'Swing' if n.endswith('Swing') or not ex else 'Animal' if ex['n'] in ('Ear', 'Tail') else 'Extra'
                p += [(n + e, -1, 1, 0, g, f'{t} {w}'.strip()) for e, w in ((('L', 'left'), ('R', 'right')) if s.two(i) else (('', ''),))]
        if s.skirt:
            p.append(('Skirt', -1, 1, 0, 'Swing', 'Skirt'))
        if s.dangle:
            p.append(('Dangle', -1, 1, 0, 'Swing', 'Hanging items'))
        s.params = {q[0]: q for q in p}

    def controls(s, half, **v):
        """values of the Live2D parameters -> controls of the own rig, as the layers of one half ('l', 'r') need them"""
        m = max([len(np.atleast_1d(a)) for a in v.values()] + [1])
        g = lambda n: torch.tensor(np.broadcast_to(np.asarray(v.get(n, s.params[n][3] if n in s.params else 0.), np.float32), (m,)).copy(), device=D)
        e, y = LETTER[half], g('AngleY')
        o = g(f'Eye{e}Open')
        t = rest_pose(m, [q['n'] for q in s.oc.extra])
        t.update(AngleX=g('AngleX'), AngleY=torch.where(y > 0, y * UP, y * DOWN) / 30, AngleZ=g('AngleZ') * TILT / 30, BodyX=g('BodyAngleX') / 10, BodyY=g('BodyAngleY') / 10, BodyZ=g('BodyAngleZ') / 10, Breath=g('Breath'),
                 EyeL=o.clamp(max=1), EyeR=o.clamp(max=1), Wide=((o - 1) / .2).clamp(0, 1), Smile=g(f'Eye{e}Smile'), BallX=GAZE * g('EyeBallX'), BallY=-GAZE * g('EyeBallY'), BrowY=BROW * g(f'Brow{e}Y'),
                 Pout=g('Pout'), Secret=g('Secret'), Puff=.65 * g('Puff'), Open=g('MouthOpenY'), U=.5 * g('MouthU'), O=.5 * g('MouthO'), Skirt=g('Skirt'), Dangle=.6 * g('Dangle'))
        t.update({k: g(k) for k in s.oc.shows})
        t['Form'] = g('MouthForm') + t['Pout'] + t['Puff'] / .65    # moods move the mouth through MouthForm, in the expression file
        for i, l in s.ch.items():
            for w, h in (('L', 'l'), ('R', 'r')):
                a = sum(g(n + (LETTER[h] if s.two(i) else '')) * k for n, k in l)
                if i < len(s.R.sw):
                    t[s.R.sw[i] + w] = a
                else:
                    t['lat'][:, 'LR'.index(w), i - len(s.R.sw)] = a
        return t

    def raised(s, y):
        """share of the body stretch at a height: whole above the shoulders, nothing below the hips"""
        m = s.oc.marks
        return 1 - sway.smooth((np.asarray(y, float) - m['shoulder']) / (m['hip'] - m['shoulder']))

    def own(s, **v):
        """places (poses, vertices, 2), opacities and drawing order of the own rig: what the file has to give"""
        a, b = s.controls('l', **v), s.controls('r', **v)
        R, r = s.R, torch.tensor([side(n) == 'r' for n in s.R.L.names], device=D)
        P = torch.where(r[R.L.vp][None, :, None], R(b), R(a)).cpu().numpy().astype(float)
        P[..., 1] -= s.lift / 10 * np.broadcast_to(np.asarray(v.get('BodyAngleY', 0.), float), (len(P),))[:, None] * s._raised()[None]
        return P, torch.where(r[None], R.opac(b), R.opac(a)).cpu().numpy(), Order(R.L)(a).cpu().numpy()

    def _raised(s):
        R = s.R
        y = s.raised(R.L.rest[:, 1].cpu().numpy())
        up = torch.tensor([s.oc[n]['follow'] in ('head', 'neck', 'arm') for n in R.L.names], device=D)[R.L.vp].cpu().numpy()
        return np.where(up, 1., y)

    # ---- poses of the own rig
    def places(s, r, t, roll=True, step=48):
        """vertex places for many poses; roll=False: without tilt and shift of head and body"""
        k = {}
        if not roll:
            for q in ('rh', 'rb', 'TH', 'TB'):
                k[q] = getattr(r, q)
                setattr(r, q, torch.zeros_like(k[q]))
        m, o = len(t['AngleX']), []
        for i in range(0, m, step):
            o.append(r({a: b[i:i + step] for a, b in t.items()}).cpu().numpy())
        for q, w in k.items():
            setattr(r, q, w)
        return np.concatenate(o).astype(np.float64)

    @staticmethod
    def flat(r, t):
        """places before head turn: rest, lids, gaze, speech"""
        d = r.full(r.d0) * torch.stack([r.sg, torch.ones_like(r.sg)], 1)
        return ((r.L.rest + d)[None] + r.offs(t)[0] + r.express(t)).cpu().numpy().astype(np.float64)

    # ---- opacity
    def fades(s, n, only=None):
        """keys the opacity of a layer needs: name -> values"""
        o, e = {}, LETTER[side(n)]
        add = lambda k, l: o.setdefault(k, set()).update(round(float(v), 4) for v in l)
        for c, p in s.oc[n]['fade']:
            if only is not None and c not in only:
                continue
            x = [float(a) for a, _ in p]
            if c == 'turn':
                add('AngleX', x)
            elif c == 'aturn':
                add('AngleX', x + [-a for a in x])
            elif c == 'bturn':
                add('BodyAngleX', [a / 3 for a in x])
            elif c == 'far':
                add('AngleX', [a if side(n) == 'r' else -a for a in x])
            elif c == 'nod':
                add('AngleY', [a / (UP if a > 0 else DOWN) * 30 for a in x])
            elif c == 'eye':
                add(f'Eye{e}Open', x)
            elif c == 'crease':
                add(f'Eye{e}Open', [.08 + .45 * a for a in x]), add(f'Eye{e}Smile', [0, 1])
            elif c == 'open':
                for k in ('MouthOpenY', 'MouthU', 'MouthO'):
                    add(k, [.02 + .07 * a for a in x] + [0, 1])
            elif c == 'pout':
                add('MouthForm', [-(.5 + .35 * a) for a in x])
                for k in ('MouthOpenY', 'MouthU', 'MouthO'):
                    add(k, [0, .02, .09, 1])
            elif c == 'smile':
                add(f'Eye{e}Smile', x)
            elif c == 'wide':
                add(f'Eye{e}Open', [1 + .2 * a for a in x])
            elif c in s.oc.shows:
                add(c, x + [0, 1])
        return {k: sorted(v_ for v_ in v if s.params[k][1] <= v_ <= s.params[k][2]) for k, v in o.items()}

    def shown(s, n, X):
        """opacity by head angle alone (turn at level nod)"""
        X = torch.tensor(np.asarray(X, np.float32), device=D)
        o = torch.ones_like(X)
        for c, p in s.oc[n]['fade']:
            if c in ('turn', 'aturn', 'far'):
                o = o * pl(p, X if c == 'turn' else X.abs() if c == 'aturn' else X if side(n) == 'r' else -X)
        return o.cpu().numpy()

    # ---- drawing order
    def orders(s):
        """number per layer and turn region: static layers keep one, moved ones get a number between the static ones around them"""
        O, N = Order(s.R.L), len(s.names)
        th = [float(v) for v in O.th if v < 30]
        reg = [0] + [1 + q for q in range(len(th))] + [1 + len(O.th) + q for q in range(len(th))]
        lists = [[int(i) for i in O.lists[q]] for q in reg]
        moved = {i for i, n in enumerate(s.names) if s.oc[n]['switch'] is not None and s.oc[n]['switch'] < 30 or s.oc[n]['far'] or s.oc[n]['under']}
        gap = max(2, min(4, 1000 // max(N, 1)))
        stat = [i for i in lists[0] if i not in moved]
        no = {i: gap * (k + 1) for k, i in enumerate(stat)}
        V = np.zeros((len(lists), N))
        for q, l in enumerate(lists):
            cur = gap // 2
            for i in l:
                cur = no[i] if i in no else cur + (cur % gap == 0)
                V[q, i] = cur
            s_ = sorted(range(N), key=lambda i: (V[q, i], i))
            if s_ != l:                                             # several moved groups in one gap: number them all
                V[q, l] = np.arange(1, N + 1) * (gap if N * gap <= 1000 else 1000 / N)
        return th, V

    # ---- texture
    def atlas(s):
        """one area per layer: only the part of it that triangles show, colour continued below the transparent edge"""
        from .export import fill
        box, img, key, own = {}, {}, {}, {}
        for n in s.names:
            a, p = np.asarray(s.P[n]['img'], np.float32), s.P[n]
            a = a / 255 if a.max() > 1.5 else a
            k = p.get('res') or s.oc.texels
            r = min(k, s.oc.texels if s.oc[n]['follow'] in ('head', 'neck') else s.body_texels)
            q = s.L.st[s.use[n]].cpu().numpy().astype(float) * [a.shape[1] * r / k, a.shape[0] * r / k]      # texels
            a = Layers._at(a, k, r)
            x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 1, 0)
            x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 1, [a.shape[1], a.shape[0]])
            img[n], box[n] = a[y0:y1, x0:x1], (q - [x0, y0])
            l = base(n) + '.l'
            own[n], key[n] = n, 0
            if side(n) == 'r' and l in img and img[l].shape == img[n].shape and np.abs(img[l][:, ::-1] - img[n]).max() < .02:
                own[n], key[n] = l, 1                               # an exact mirror uses the same area turned over
        l, pad = [n for n in s.names if own[n] == n], 6
        pos, pages = skyline([img[n].shape[1::-1] for n in l], s.page, pad)
        T = np.zeros((pages, s.page, s.page, 4), np.uint8)
        at = dict(zip(l, pos))
        for n in l:
            q, x, y = at[n]
            a = img[n]
            c = np.dstack([fill(np.pad(a, ((pad, pad), (pad, pad), (0, 0)))), np.pad(a[..., 3], pad)])
            T[q, y - pad:y + a.shape[0] + pad, x - pad:x + a.shape[1] + pad] = (c.clip(0, 1) * 255 + .5).astype(np.uint8)
        uv = {}
        for n in s.names:
            q, x, y = at[own[n]]
            b = box[n].copy()
            if key[n]:
                b[:, 0] = img[n].shape[1] - b[:, 0]
            uv[n] = (q, (b + [x, y]) / s.page)
        return T, uv

    # ---- the model
    def build(s, verbose=True):
        oc, L, R, tol = s.oc, s.L, s.R, s.tol
        foot, top = float(L.rest[:, 1].max()), float(L.rest[:, 1].min())
        wide = max(oc.cx - float(L.rest[:, 0].min()), float(L.rest[:, 0].max()) - oc.cx)
        m = .06 * (foot - top)
        W, H = 2 * math.ceil(wide + m), math.ceil(foot - top + 2 * m)
        s.shift = np.array([W / 2 - oc.cx, m - top])                 # canonical px -> canvas px
        M = s.M = Moc(W, H, (W / 2, H / 2), max(W, H))
        w = lambda p: M.world(np.asarray(p) + s.shift)
        for n, lo, hi, d, *_ in s.params.values():
            M.param('Param' + n, lo, hi, d)
        ax = lambda n, k: ('Param' + n, k)
        part = {q: M.part('Part' + q) for q in ('Body', 'Head', 'Hair', 'Eyes', 'Mouth')}
        c0 = np.array([oc.cx, oc.ny])
        s.T, uv = s.atlas()
        th, V = s.orders()
        s.report = {}
        # head: tilt and shift
        g = dict(AngleX=[-30, -15, 0, 15, 30], AngleY=[-30, -15, 0, 15, 30], AngleZ=[-30, -15, 0, 15, 30], BodyAngleX=[-10, 0, 10], BodyAngleY=[-10, 10], BodyAngleZ=[-10, 0, 10], Breath=[0, 1])
        v, shape = self_grid(g)
        q = R.pose(s.controls('l', **v))
        o = c0 + q['TH'].cpu().numpy() + np.outer(-s.lift / 10 * v['BodyAngleY'], [0, 1])
        head = M.rotation('HeadRoll', -1, [ax(*a) for a in g.items()], np.degrees(q['ro'].cpu().numpy()).reshape(shape), w(o), part=part['Head'])
        # arms: go with the shoulders
        g = dict(BodyAngleX=[-10, 0, 10], BodyAngleY=[-10, 10], BodyAngleZ=[-10, -5, 0, 5, 10], Breath=[0, 1])
        v, shape = self_grid(g)
        q, f = R.pose(s.controls('l', **v)), R.prof[0].cpu().numpy()
        o = c0 + q['TB'].cpu().numpy() * f[2] + np.outer(-s.lift / 10 * v['BodyAngleY'], [0, 1])
        arm = M.rotation('ArmRoll', -1, [ax(*a) for a in g.items()], np.degrees(q['rb'].cpu().numpy() * f[1]).reshape(shape), w(o), part=part['Body'])
        # samples of the turn: knots of the rig, all opacity keys, places where the drawing order changes
        X = set(np.arange(-30, 30.1, 2.5).round(4).tolist()) | {q for n in s.names for q in s.fades(n).get('AngleX', [])} | {f * q for t in th for f in (-1, 1) for q in (t, t + .02)}
        X = np.array(sorted(q for q in X if -30 <= q <= 30))
        by = lambda f: [n for n in s.names if f(oc[n])]
        kind = {n: next((c for c in CLASS if c in oc[n]['expr']), None) for n in s.names}
        A, B, N_ = by(lambda a: a['follow'] == 'head'), by(lambda a: a['follow'] == 'body'), by(lambda a: a['follow'] == 'neck')
        s.todo = {}
        s._head(M, head, A, kind, X, th, V, ax, w, part, tol)
        s._body(M, arm, by(lambda a: a['follow'] in ('body', 'arm')), th, V, ax, w, part, tol)
        s._neck(N_, X, V, ax, w, tol)
        tq = L.sg0.cpu().numpy()
        for n in s.names:
            s._show(n)
        for n in s.names:                                           # meshes in the order of the layers: their index settles equal numbers
            d = s.todo[n]
            tri, i = s.tri[n].copy(), L.ix[n]
            f = tq[L.tp.cpu().numpy() == i] < 0
            tri[f] = tri[f][:, ::-1]                                # front side in the file: clockwise on the screen
            M.mesh(n.replace('.', '_'), d['parent'], [ax(*a) for a in d['axes'].items()], d['points'], uv[n][1], tri, texture=uv[n][0], opacity=d['opacity'], order=d['order'],
                   masks=[s.no[s.mask[n]]] if n in s.mask else [], flags=0 if oc[n]['flip'] else DOUBLE, part=d['part'])
        if verbose:
            k = [int(np.prod([len(a) for a in s.todo[n]['axes'].values()])) for n in s.names]
            print(f'{len(s.names)} meshes, {sum(len(s.use[n]) for n in s.names)} vertices, {sum(k)} keyforms (most: {s.names[int(np.argmax(k))]} {max(k)}), {len(s.params)} parameters, {len(s.T)} texture pages of {s.page}')
            print('lattices, largest distance to the rig (px):', '; '.join(f'{a} {b:.2f}' for a, b in s.report.items()))
        return M

    def _span(s, n, X, must=()):
        """samples of the turn a layer needs at all: where it is seen, or everywhere when it cuts another one"""
        o = s.shown(n, X)
        if n in s.masks or o.min() > 0 and not s.fades(n, HEADTURN).get('AngleX'):
            a, b = 0, len(X) - 1
        else:
            i = np.nonzero(o > 1e-6)[0]
            a, b = max(i[0] - 1, 0), min(i[-1] + 1, len(X) - 1)
        k = {a, b} | {int(np.abs(X - v).argmin()) for v in list(must) + s.fades(n, HEADTURN).get('AngleX', []) + [0.] if X[a] - 1e-6 <= v <= X[b] + 1e-6}
        return a, b, k

    def _opacity(s, n, axes, r, turn=True):
        """opacity on the grid of a layer; turn=False: without the share of the head turn, which its lattice has"""
        f = [q for q in s.oc[n]['fade'] if (turn or q[0] not in HEADTURN) and q[0] not in s.oc.shows]
        if not f:
            return 1.
        need = {a: k for a, k in axes.items() if a in s.fades(n)}
        v, shape = self_grid(need)
        c = r.channels(s.controls(side(n) or 'l', **v))
        o = torch.ones(max(1, int(np.prod(shape))), device=D)
        for k, p in f:
            q = c[k]
            o = o * pl(p, q[side(n) or 'l'] if isinstance(q, dict) else q)
        return o.cpu().numpy().reshape([len(k) if a in need else 1 for a, k in axes.items()])

    def _show(s, n):
        """controls that only show or hide a layer: an axis of their own with the same places"""
        d = s.todo[n]
        for c, p in s.oc[n]['fade']:
            if c not in s.oc.shows or d.get('shown'):
                continue
            k = s.fades(n)[c]
            m = len(d['axes'])
            op, no = np.asarray(d['opacity'], float), np.asarray(d['order'], float)
            d['axes'], d['points'] = {**d['axes'], c: k}, np.stack([d['points']] * len(k), -3)
            v = pl(p, torch.tensor(k, device=D, dtype=torch.float32)).cpu().numpy()
            d['opacity'] = op.reshape(op.shape if op.ndim else (1,) * m)[..., None] * v
            d['order'] = no[..., None] if no.ndim else float(no)

    def _order(s, n, axes, th, V):
        """drawing order on the grid of a layer (changes only with the turn)"""
        i = s.no[n]
        if not th or len(set(V[:, i])) == 1:
            return float(V[0, i])
        k = np.array(axes['AngleX'])
        q = np.array([V[0 if abs(x) <= th[0] else sum(abs(x) > t for t in th) + (len(th) if x > 0 else 0), i] for x in k])
        return q.reshape([-1 if a == 'AngleX' else 1 for a in axes])

    def _swing(s, n, r):
        """swing parameters a layer answers to: name -> channel of the rig, own value at 1"""
        i, o = r.L.ix[n], {}
        a, b = int(r.L.vo[i]), int(r.L.vo[i + 1])
        S = (r.S * r.smask[..., None])[r.src[a:b]].abs().amax((0, 2)).cpu().numpy()
        for c, l in s.ch.items():
            if S[c] > .05:
                for name, k in l:
                    o[name + (LETTER[side(n)] if s.two(c) else '')] = c, k
        return o

    def _head(s, M, head, A, kind, X, th, V, ax, w, part, tol):
        oc, c0 = s.oc, np.array([s.oc.cx, s.oc.ny])
        if not A:
            return
        r = narrow(s.R.L, s.R, A)
        at = {n: slice(int(r.L.vo[r.L.ix[n]]), int(r.L.vo[r.L.ix[n] + 1])) for n in A}
        use = {n: s.use[n] - int(s.L.vo[s.L.ix[n]]) for n in A}
        v, shape = self_grid(dict(AngleX=X, AngleY=YS))
        P0 = s.places(r, s.controls('l', **v), roll=False).reshape(shape + (-1, 2)) - c0
        ppu = M.ppu
        # swing: hair moves after the turn, the same way at every angle; ears before it
        rest = {}
        one, late = s.controls('l'), {}
        base_ = s.places(r, one, roll=False)[0]
        for c, l in s.ch.items():
            n1 = r.sw[c] if c < len(r.sw) else None
            for name, k in l:
                val = {name + e: 1. for e in (('L', 'R') if s.two(c) else ('',))}
                if n1 in s.oc.local:
                    if not any(oc[n]['sway'] and n1 in oc[n]['sway'] for n in A):
                        continue
                    if (c, 1.) not in rest:
                        rest[c, 1.] = (s.places(r, s.controls('l', **v, **val), roll=False).reshape(P0.shape) - c0 - P0) / k
                    late[name] = rest[c, 1.] * k
                else:
                    late[name] = (s.places(r, s.controls('l', **val), roll=False)[0] - base_)[None, None]
        yk = np.array(YS, float)
        for n in A:
            if kind[n]:
                continue
            i, sl, u = s.no[n], at[n], use[n]
            moved = len(set(V[:, i])) > 1
            a, b, must = s._span(n, X, [f * q for t in th for f in (-1, 1) for q in (t, t + .02)] if moved else ())
            Q = P0[a:b + 1][:, :, sl][:, :, u]
            kx = [q + a for q in pick_keys(X[a:b + 1], Q, [q - a for q in must], tol)]
            ky = pick_keys(yk, P0[kx][:, :, sl][:, :, u].transpose(1, 0, 2, 3), [0, YS.index(0), len(YS) - 1], tol)
            axes = dict(AngleX=X[kx].tolist(), AngleY=yk[ky].tolist())
            G = P0[np.ix_(kx, ky)][:, :, sl][:, :, u]
            for name, (c, k) in s._swing(n, r).items():
                d = late[name[:-1] if s.two(c) else name][:, :, sl][:, :, u]
                d = d[np.ix_(kx, ky)] if d.shape[0] > 1 else d
                if np.abs(d).max() < .05:
                    continue
                axes[name] = [-1, 1]
                d = d.reshape(d.shape[:2] + (1,) * (G.ndim - 4) + d.shape[2:])
                G = np.stack([G - d, G + d], -3)
            G, = whole(axes, [G])
            s.todo[n] = dict(parent=head, axes=axes, points=G / ppu, opacity=s._opacity(n, axes, r), order=s._order(n, axes, th, V), part=part['Hair' if oc[n]['role'] in sway.GROUP else 'Head'])
        s._mouth(M, head, r, [n for n in A if kind[n] == 'mouth'], at, use, X, th, V, ax, part, tol)
        # features: one lattice per layer of an eye and per brow (and per drawn side picture): layers of different depth do not fit into one
        G = {}
        for n in A:
            if kind[n] and kind[n] != 'mouth':
                c = oc[n].get('cut')
                view = c.get('view') if isinstance(c, dict) and c.get('twin') else None
                G.setdefault((kind[n], side(n), view, json.dumps([f for f in oc[n]['fade'] if f[0] in HEADTURN]) + (n if kind[n] == 'eye' else '')), []).append(n)
        for (k, sd, view, _), l in G.items():
            s._feature(M, head, r, k, sd, view, l, at, use, X, P0, th, V, ax, part, tol)

    def _mouth(s, M, head, r, l, at, use, X, th, V, ax, part, tol):
        """layers of the mouth: places for every pair of turn and nod with every shape"""
        if not l:
            return
        oc, c0, u = s.oc, np.array([s.oc.cx, s.oc.ny]), s.u
        sub = narrow(r.L, r, l)
        ex = {'MouthForm': [-1, 0, 1], 'MouthOpenY': [0, .5, 1], 'MouthU': [0, 1], 'MouthO': [0, 1]}
        some = [{}, {'MouthForm': 1.}, {'MouthForm': -1.}, {'MouthOpenY': .5}, {'MouthOpenY': 1.}, {'MouthOpenY': 1., 'MouthForm': 1.}, {'MouthU': 1.}, {'MouthO': 1.}]
        yk, G = np.array(YS, float), {}
        v, shape = self_grid(dict(AngleX=X, AngleY=YS))
        Q = np.stack([s.places(sub, s.controls('l', **v, **o), roll=False, step=128) for o in some], 1).reshape(shape + (len(some), -1, 2))
        spot = {n: np.arange(int(sub.L.vo[sub.L.ix[n]]), int(sub.L.vo[sub.L.ix[n] + 1]))[use[n]] for n in l}
        # the same keys for all layers: whatever is lost between two keys, lips, teeth and inside lose together
        span = [s._span(n, X, [f * q for t in th for f in (-1, 1) for q in (t, t + .02)] if len(set(V[:, s.no[n]])) > 1 else ()) for n in l]
        a, b, must = min(q[0] for q in span), max(q[1] for q in span), set().union(*(q[2] for q in span))
        q = Q[:, :, :, np.concatenate(list(spot.values()))]
        kx = [c + a for c in pick_keys(X[a:b + 1], q[a:b + 1], [c - a for c in must], 16 * tol)]
        ky = pick_keys(yk, q[kx].swapaxes(0, 1), [0, YS.index(0), len(YS) - 1], 16 * tol)
        for n in l:
            j, axes = spot[n], {}
            for a, k in ex.items():                                 # shapes this layer answers to
                d = max(float(np.abs(np.diff(s.places(sub, s.controls('l', **{**o, a: k}), roll=False)[:, j], axis=0)).max()) for o in ({}, {'MouthOpenY': 1.}) if a not in o)
                if d > .05:
                    axes[a] = k
            axes = {**axes, 'AngleX': X[kx].tolist(), 'AngleY': yk[ky].tolist()}
            v, shape = self_grid(axes)
            G[n] = axes, s.places(sub, s.controls('l', **v), roll=False, step=256)[:, j].reshape(shape + (-1, 2)) - c0
        p, q, fade = part['Mouth'], np.concatenate([g.reshape(-1, 2) for _, g in G.values()]), {}
        box = (*(q.min(0) - .1 * u), *(q.max(0) + .1 * u))
        # the whole mouth goes sideways, less on a face that has turned away
        z = np.stack([[lattice(box, 1, 1) + [.045 * u * f * h, 0] for h in (.25, 1, .25)] for f in (-1, 0, 1)])
        up = M.warp('DeformMouthShift', head, [ax('MouthX', [-1, 0, 1]), ax('AngleX', [-30, 0, 30])], 1, 1, z / M.ppu, part=p)
        for n in l:
            axes, g = G[n]
            g, = whole(axes, [g])
            fd = s.fades(n)
            if fd:                                                  # what shows and hides a layer sits in a deformer of its own: its keys would multiply with those of the shapes
                f = json.dumps(oc[n]['fade'])
                if f not in fade:
                    for a, k in fd.items():
                        lo, hi = s.params[a][1:3]
                        o = [lo]
                        for q in sorted(set(k) | {hi}):
                            if q - o[-1] >= .012:                   # two keys closer than the runtime can tell apart become one
                                o.append(q)
                        fd[a] = o
                    shape, op = tuple(len(k) for k in fd.values()), np.asarray(s._opacity(n, fd, r))
                    for a, q in oc[n]['fade']:
                        if a in s.oc.shows:
                            op = op * pl(q, torch.tensor(fd[a], device=D, dtype=torch.float32)).cpu().numpy().reshape([-1 if c == a else 1 for c in fd])
                    fade[f] = M.warp(f'DeformMouthFade{len(fade)}', up, [ax(*q) for q in fd.items()], 1, 1, np.broadcast_to(lattice((0, 0, 1, 1), 1, 1), shape + (4, 2)), opacity=op, part=p)
            s.todo[n] = dict(shown=True, parent=fade[f] if fd else up, axes=axes, points=local(g, box), opacity=1., order=s._order(n, axes, th, V), part=p)

    def _feature(s, M, head, r, k, sd, view, l, at, use, X, P0, th, V, ax, part, tol):
        oc, e, u = s.oc, LETTER[sd], s.u
        name = CLASS[k] + (e if sd else '') + (view or '') + (base(l[0]) if k == 'eye' else '')
        while 'Deform' + name in M.ids:
            name += 'b'
        ids = np.concatenate([np.arange(at[n].start, at[n].stop)[use[n]] for n in l])
        hb = [n for n in s.names if oc[n]['role'] == 'brow' and side(n) == sd and n in r.L.ix] if k == 'brow' else []
        sub = narrow(r.L, r, l)
        spot = {n: np.arange(int(sub.L.vo[sub.L.ix[n]]), int(sub.L.vo[sub.L.ix[n] + 1]))[use[n]] for n in l}
        # keys of the expression
        lids = [round(float(q), 4) for q in EK] + [1.2]
        ex = dict(eye={f'Eye{e}Open': lids, f'Eye{e}Smile': [0, 1], 'Pout': [0, 1], 'Secret': [0, 1], 'Puff': [0, 1], 'EyeBallX': [-1, 1], 'EyeBallY': [-1, 1]},
                  brow={f'Eye{e}Open': lids, f'Eye{e}Smile': [0, 1], 'Pout': [0, 1], 'Secret': [0, 1], 'Puff': [0, 1], f'Brow{e}Y': [-1, 1], f'Brow{e}Angle': [-1, 0, 1]})[k]
        ex = {a: b for a, b in ex.items() if a in s.params}
        half = sd or 'l'
        flat0 = s.flat(r, s.controls(half))[0]
        ctr = np.concatenate([flat0[at[n]][use[n]] for n in hb or l]).mean(0)

        def spots(n, axes):
            """flat places of one layer on a grid of expression keys"""
            v, shape = self_grid(axes) if axes else ({}, ())
            q = s.flat(sub, s.controls(half, **{a: b for a, b in v.items() if not a.endswith('Angle')}))[:, spot[n]]
            if len(q) == 1 and shape:
                q = np.broadcast_to(q, (int(np.prod(shape)),) + q.shape[1:])
            t = v.get(f'Brow{e}Angle')
            if t is not None:                                       # + lifts the inner end
                a = np.radians(11. * t) * (1 if sd == 'r' else -1)
                d = q - ctr
                q = ctr + np.stack([d[..., 0] * np.cos(a)[:, None] - d[..., 1] * np.sin(a)[:, None], d[..., 0] * np.sin(a)[:, None] + d[..., 1] * np.cos(a)[:, None]], -1)
            return q.reshape(shape + q.shape[1:])
        F, axes_ = {}, {}
        for n in l:
            fd = {a: b for a, b in s.fades(n).items() if a not in ('AngleX', 'AngleY')}
            axes = {}
            for a, keys in ex.items():
                d = 0.
                for o in ({}, {f'Eye{e}Open': 0.}, {f'Eye{e}Smile': 1.}):
                    if a in o:
                        continue
                    q = np.stack([spots(n, {**{c: [f] for c, f in o.items()}, a: [f]}).reshape(-1, 2) for f in keys])
                    d = max(d, float(np.abs(q - q[:1]).max()))
                if d > .05 or a in fd:
                    b = sorted(set(keys) | set(fd.get(a, [])))
                    keep = [b[0]]
                    for f in b[1:]:                                 # two keys closer than the runtime can tell apart become one
                        if f - keep[-1] < .012:
                            keep[-1] = f if f in keys else keep[-1]
                        else:
                            keep.append(f)
                    axes[a] = keep
            axes_[n], F[n] = axes, spots(n, axes)
        allp = np.concatenate([F[n].reshape(-1, 2) for n in l])
        lo, hi = allp.min(0), allp.max(0)
        m = .04 * (hi - lo) + .02 * u
        box = (*(lo - m), *(hi + m))
        # turn: samples at rest decide the keys; then the lattice is fitted to rest and expressions
        a, b, must = s._span(l[0], X)
        Q = P0[a:b + 1][:, :, ids]
        kx = [q + a for q in pick_keys(X[a:b + 1], Q, [q - a for q in must], tol * .7)]
        yk = np.array(YS, float)
        ky = pick_keys(yk, P0[kx][:, :, ids].transpose(1, 0, 2, 3), [0, YS.index(0), len(YS) - 1], tol * .7)
        g = dict(AngleX=X[kx].tolist(), AngleY=yk[ky].tolist())
        some = dict(eye=[{}, {f'Eye{e}Open': 0.}, {f'Eye{e}Open': .5}, {f'Eye{e}Open': 0., f'Eye{e}Smile': 1.}, {f'Eye{e}Open': 1.2}, {'EyeBallX': 1., 'EyeBallY': 1.}, {'EyeBallX': -1., 'EyeBallY': -1.}],
                    brow=[{}, {f'Eye{e}Open': 0.}, {f'Eye{e}Smile': 1.}, {f'Brow{e}Y': 1.}, {f'Brow{e}Y': -1.}])[k]
        v, shape = self_grid(g)
        q, T, wt, c0 = [], [], [], np.array([oc.cx, oc.ny])
        j = np.concatenate([spot[n] for n in l])
        for o in some:
            q.append(s.flat(sub, s.controls(half, **o))[0][j])
            T.append(s.places(sub, s.controls(half, **v, **o), roll=False)[:, j] - c0)
            wt.append(np.full(len(j), 1. if not o else .35))
        q, T, wt = np.concatenate(q), np.concatenate(T, 1), np.concatenate(wt)
        cols, rows = [int(np.clip(round((box[c + 2] - box[c]) / (.085 * u)), 3, 9)) for c in (0, 1)]
        Wp, far = fit_lattice(local(q, box), T, cols, rows, wt)
        s.report[name] = far
        if far > 3:                                                 # which expression does not fit into the turned face
            e = np.abs(np.einsum('np,kpc->knc', weights(local(q, box), cols, rows), Wp) - T).max((0, 2)).reshape(len(some), -1).max(1)
            s.report[name + ' at ' + ', '.join(f'{a} {b:g}' for a, b in some[int(e.argmax())].items())] = float(e.max())
        Wp, = whole(g, [Wp.reshape(shape + (-1, 2))])
        op = s.shown(l[0], g['AngleX']).reshape(-1, 1) * np.ones((1, len(ky)))
        if any(n in s.masks for n in l):
            op = np.maximum(op, .005)
        p = part['Eyes']
        d = M.warp('Deform' + name, head, [ax(*q) for q in g.items()], cols, rows, Wp / M.ppu, opacity=op, part=p)
        for n in l:
            pts = local(F[n], box)
            half_op = s._opacity(n, axes_[n], r, turn=False)
            s.todo[n] = dict(parent=d, axes=axes_[n], points=pts, opacity=half_op, order=float(V[0, s.no[n]]), part=p)

    def _body(s, M, arm, B, th, V, ax, w, part, tol):
        oc, c0 = s.oc, np.array([s.oc.cx, s.oc.ny])
        if not B:
            return
        r = narrow(s.R.L, s.R, B)
        at = {n: slice(int(r.L.vo[r.L.ix[n]]), int(r.L.vo[r.L.ix[n] + 1])) for n in B}
        use = {n: s.use[n] - int(s.L.vo[s.L.ix[n]]) for n in B}
        X = np.array(sorted({round(float(q), 4) for q in np.linspace(-10, 10, 25)} | {q for n in B for q in s.fades(n).get('BodyAngleX', [])}))
        P0 = s.places(r, s.controls('l', BodyAngleX=X), roll=False)
        i0 = int(np.abs(X).argmin())
        add, val = {}, []
        for c, l in s.ch.items():
            val += [(name, name, {name + e: 1. for e in (('L', 'R') if s.two(c) else ('',))}) for name, k in l]
        val += [('Breath', 'Breath', {'Breath': 1.})] + ([('Skirt', 'Skirt', {'Skirt': 1.})] if s.skirt else [])
        for key, _, v in val:
            add[key] = s.places(r, s.controls('l', BodyAngleX=X, **v), roll=False) - P0
        dang = None
        if s.dangle:
            dk = [-1, -.5, 0, .5, 1]
            dang = np.stack([s.places(r, s.controls('l', Dangle=d), roll=False)[0] - P0[i0] for d in dk])
        G, body, hips = {}, {}, oc.hips()
        rods = [a_ for a_, _ in (q.split('*') for q in oc.products if len(set(q.split('*'))) == 1)]      # channels of a tail that bends as a rod
        for n in B:
            if oc[n]['follow'] == 'body':
                k = 'Tail' if rods and set(rods) <= set(oc[n]['sway']) else 'Legs' if oc.stand and oc[n]['block'] and oc[n]['role'] == 'leg' else 'Hips' if n in hips else 'Body'
                body.setdefault(k, []).append(n)
        for n in body.get('Tail', []):                              # wide bends: a grid of poses, not sums of straight ways
            five = [-1, -.5, 0, .5, 1]
            axes = {name: np.linspace(-1, 1, 7).round(4).tolist() if name.endswith('Swing') else five for c, l in s.ch.items() if c < len(r.sw) and r.sw[c] in rods for name, _ in l}
            v, shape = self_grid(axes)
            q = narrow(r.L, r, [n])
            j = np.arange(int(q.L.vo[q.L.ix[n]]), int(q.L.vo[q.L.ix[n] + 1]))[use[n]]
            G[n] = axes, s.places(q, s.controls('l', **v), roll=False, step=256)[:, j].reshape(shape + (-1, 2))
        for n in B:
            if n in G:
                continue
            sl, u = at[n], use[n]
            isarm = oc[n]['follow'] == 'arm'
            kx = pick_keys(X, P0[:, sl][:, u], [0, i0, len(X) - 1] + [int(np.abs(X - q).argmin()) for q in s.fades(n).get('BodyAngleX', [])], tol)
            axes, g = dict(BodyAngleX=X[kx].round(4).tolist()), P0[kx][:, sl][:, u]
            todo = {**s._swing(n, r), **({'Breath': None} if isarm else {}), **({'Skirt': None} if s.skirt else {})}
            for name in todo:
                key = name if name in add else name[:-1]
                d = add[key][kx][:, sl][:, u]
                if np.abs(d).max() < .05:
                    continue
                lo = 0 if name == 'Breath' else -1
                axes[name] = [lo, 1]
                d = d.reshape(d.shape[:1] + (1,) * (g.ndim - 3) + d.shape[1:])
                g = np.stack([g + lo * d, g + d], -3)
            if s.dangle and np.abs(dang[:, sl][:, u]).max() > .05:
                axes['Dangle'] = dk
                g = g[..., None, :, :] + dang[:, sl][:, u]
            f = s.fades(n, HEADTURN).get('AngleX')
            if f or len(set(V[:, s.no[n]])) > 1:
                axes['AngleX'] = sorted(set(f or []) | ({q * t_ for t in th for q in (-1, 1) for t_ in (t, t + .02)} if len(set(V[:, s.no[n]])) > 1 else set()))
                g = np.repeat(g[..., None, :, :], len(axes['AngleX']), -3)
                g, = whole(axes, [g])
            G[n] = axes, g
        roll = {}
        for k, l in body.items():                                   # one lattice for lean, shift, stretch and breath of parts that go together
            allp = np.concatenate([G[n][1].reshape(-1, 2) for n in l])
            lo, hi = allp.min(0), allp.max(0)
            m = .03 * (hi - lo) + 2
            box = (*(lo - m), *(hi + m))
            cols, rows = [int(np.clip(round((box[c + 2] - box[c]) / q), 1 if k == 'Tail' else 4, 1 if k == 'Tail' else 24)) for c, q in ((0, .8 * s.u), (1, .7 * s.u))]
            g = dict(BodyAngleX=[-10, -5, 0, 5, 10] if k == 'Tail' else [-10, 0, 10], BodyAngleY=[-10, 10], BodyAngleZ=[-10, 0, 10], Breath=[0, 1])
            v, shape = self_grid(g)
            j = np.concatenate([np.arange(at[n].start, at[n].stop)[use[n]] for n in l])
            ry = s.raised(r.L.rest[:, 1].cpu().numpy())[j]
            T = s.places(r, s.controls('l', **v))[:, j]
            T[..., 1] -= s.lift / 10 * v['BodyAngleY'][:, None] * ry
            C, far = np.zeros((len(T), (cols + 1) * (rows + 1), 2)), 0.
            for bx in g['BodyAngleX']:
                q = local(P0[i0 if k == 'Tail' else int(np.abs(X - bx).argmin())][j], box)      # the tail has no keys for the body: it goes along as one piece
                m_ = v['BodyAngleX'] == bx
                C[m_], f = fit_lattice(q, T[m_], cols, rows, lam=1e-6 if k == 'Tail' else .002)
                far = max(far, f)
            s.report[k] = far
            roll[k] = box, M.warp(k + 'Roll', -1, [ax(*q) for q in g.items()], cols, rows, w(C).reshape(shape + (-1, 2)), part=part['Body'])
        where = {n: k for k, l in body.items() for n in l}
        for n in B:
            axes, g = G[n]
            isarm = oc[n]['follow'] == 'arm'
            box, up = (None, arm) if isarm else roll[where[n]]
            s.todo[n] = dict(parent=up, axes=axes, points=(g - c0) / M.ppu if isarm else local(g, box), opacity=s._opacity(n, axes, r), order=s._order(n, axes, th, V), part=part['Body'])

    def _neck(s, N, X, V, ax, w, tol):
        if not N:
            return
        r = narrow(s.R.L, s.R, N)
        for n in N:
            u = s.use[n] - int(s.L.vo[s.L.ix[n]])
            j = np.arange(int(r.L.vo[r.L.ix[n]]), int(r.L.vo[r.L.ix[n] + 1]))[u]
            a, b, must = s._span(n, X)
            Q = s.places(r, s.controls('l', AngleX=X[a:b + 1]))[:, j]
            kx = [q + a for q in pick_keys(X[a:b + 1], Q, [q - a for q in must], 2 * tol)]
            axes = dict(AngleX=X[kx].tolist(), AngleY=[-30, 0, 30], AngleZ=[-30, 0, 30], BodyAngleX=[-10, 0, 10], BodyAngleY=[-10, 10], BodyAngleZ=[-10, 0, 10], Breath=[0, 1])
            v, shape = self_grid(axes)
            g = s.places(r, s.controls('l', **v), step=512)[:, j]
            g[..., 1] -= s.lift / 10 * v['BodyAngleY'][:, None]
            g, = whole(axes, [g.reshape(shape + (-1, 2))])
            s.todo[n] = dict(parent=-1, axes=axes, points=w(g), opacity=s._opacity(n, axes, r), order=float(V[0, s.no[n]]), part=0)


def self_grid(axes):
    """keys per axis -> values of every grid point per name (first axis slowest), shape of the grid"""
    k = [np.asarray(v, float) for v in axes.values()]
    g = np.meshgrid(*k, indexing='ij') if k else []
    return {n: a.ravel() for n, a in zip(axes, g)}, tuple(len(a) for a in k)
