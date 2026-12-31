"""Side pictures as end points of the turn.

A picture of the character turned to one side shows where every part has to be when the model has turned that far; everything
between it and the neutral picture is interpolation between given artwork. For each such picture oc.json has
  "turns": {"045": {"at": -30, "marks": "views/045.json"}, ...}        at: slider value that shows this picture, negative when the
                                                                      face looks to the viewer's LEFT (read it from the picture, not from its name)
and the marks file says what is where (front coordinates x, y; coordinates in the side picture X, Y; both canonical px):
  "anchor":  [[x, y], [X, Y]]    one point of the choker or neck: the picture is laid over the model so that this point sits on the body
  "body":    slider value of the BODY that shows the picture (in "turns" beside "at"; default: the same as "at")
  "feet":    [[x, y], [X, Y]]    middle between the ankles: stays where it is; between neck and feet the picture is moved gradually
  "fields":  {"face": {"parts": [names, "Name.*", "@role"], "pairs": [[x, y, X, Y], ...], "soft": 1}, ...}   parts that move as one sheet.
             Everything on the face belongs into one field: then an eye can never leave the face.
             "like": [strand names] uses the lines of these strands instead of (or beside) pairs (hidden hair below them)
             "from": "045": x, y are places in that side picture, for parts that were cut there
  "strands": {"LockA.l": [[X, Y], ... root to tip], ...}  the line of the same strand in the side picture; as dict: "line", "start" (its
             hidden beginning there, joined before the line), "front" (its line in the neutral picture when "start" + the first "stroke" of its
             cut data is not it), "width" (factor across), "edges": false, "hidden": true (not seen in this picture)
             or "sides": [its two edges there, root to tip]: the finished lock is fitted between them and needs no twin
  "seeds":   {"Face": [[[X, Y], ...], ...], "other": ...}  strokes on what lies between the strands, so the borders are found right
  "behind":  [names]             parts that lie behind the face in this picture
  "edges":   false               no outlines are measured in this picture, only the lines of the strands count
With "yaw": 78 in oc.json the head turns that far at slider 30. It then takes two pictures per side, about 45 and 90 degrees: at = degrees * 30 / yaw,
beyond 30 for the profile. The profile only needs marks for the head.
A part whose "cut" has "view" and "home" exists only in the side picture (back hair that comes into sight, the line of the nose from
the side): "home" says where it hides in the neutral pose, as [[X, Y, x, y], ...] or as the name of a field.

measure() finds the strands' own outlines in both pictures, so the lines given by hand only have to run somewhere along the middle.
solve() turns the places into numbers of the rig. Per vertex x(a) = u + o sin a + e (1 - cos a): the path of a point on a turning
head through left picture, neutral picture and right picture; o is its depth and also serves the nod. With profile pictures see path()."""
import json, math, os
import numpy as np
import torch
from .config import base, side, LOCAL
from .render import D
from .rig import rest_pose, KX

KNOTS = [k for k in KX if k]


def turns(oc):
    """name of the picture -> marks (with 'at')"""
    if getattr(oc, '_turns', None) is None:
        o = {}
        for v, t in oc.c.get('turns', {}).items():
            f = oc.at(t['marks']) if t.get('marks') else None
            m = json.load(open(f, encoding='utf8')) if f and os.path.exists(f) else {}
            o[v] = {**m, **{k: q for k, q in t.items() if k != 'marks'}, 'file': f}
        oc._turns = o
    return dict(oc._turns)


def pick(oc, names):
    """names, 'Name.*' and '@role' -> parts"""
    o = []
    for n in names:
        o += oc.by_role(n[1:]) if n[0] == '@' else [m for m in oc.parts if base(m) == n[:-2]] if n.endswith('.*') else [n]
    return [n for n in o if n in oc.at_]


def strand_of(m, n):
    s = m.get('strands', {}).get(n)
    return None if s is None else dict(line=s) if isinstance(s, list) else s


def front_line(oc, n, s):
    from .cut import resolve, lock_line
    if s.get('front'):
        return s['front']
    c = resolve(oc, n)
    l = lock_line(c) if c else []
    if not l:
        raise ValueError(f'{n}: no "stroke" in its cut data, give "front" with its line in the neutral picture')
    return l[0]


# ---------------------------------------------------------------------------------------------------- outlines of the strands in both pictures
def sample(line, m=25):
    """m points at equal way along a line, and the directions across"""
    from .cut import smooth_curve
    q = smooth_curve(np.asarray(line, float)[:, :2], False, .25)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    t = np.linspace(0, d[-1], m)
    p = np.stack([np.interp(t, d, q[:, i]) for i in (0, 1)], 1)
    g = np.gradient(p, axis=0)
    g /= np.maximum(np.linalg.norm(g, axis=1), 1e-6)[:, None]
    return p, np.stack([-g[:, 1], g[:, 0]], 1)


def to_tip(C, lab, n, line, far=9.):
    """the line prolonged to the farthest seen point of the strand beyond its last point"""
    l = np.asarray(line, float)[:, :2]
    i, k = C.rank[n] + 1, C.k
    e = l[-1] - l[-2]
    e /= max(np.linalg.norm(e), 1e-6)
    r = int(far * k)
    c = np.round((l[-1] - C.o) * k).astype(int)
    y0, x0 = max(0, c[1] - r), max(0, c[0] - r)
    y, x = np.nonzero(lab[y0:c[1] + r, x0:c[0] + r] == i)
    if not len(x):
        return line
    p = np.stack([(x + x0 + .5) / k + C.o[0], (y + y0 + .5) / k + C.o[1]], 1)
    s = (p - l[-1]) @ e
    a = np.abs((p - l[-1]) @ np.array([-e[1], e[0]]))
    ok = (s > .4) & (a < .9 * s + 1.5)
    if not ok.any():
        return line
    q = p[ok][np.argmax(s[ok])]
    return np.concatenate([l, q[None]]).tolist()


def outline(C, lab, n, P, N, reach=48.):
    """signed distance from the middle line to the strand's own outline on both sides; nan where another part covers it"""
    i, k, o = C.rank[n] + 1, C.k, np.full((len(P), 2), np.nan)
    r = np.arange(0, reach, 1 / k)
    for m, (p, v) in enumerate(zip(P, N)):
        for s, g in enumerate((-1, 1)):
            q = np.round((p + v * g * r[:, None] - C.o) * k - .5).astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < C.W) & (q[:, 1] < C.H)
            l = np.where(ok, lab[np.clip(q[:, 1], 0, C.H - 1), np.clip(q[:, 0], 0, C.W - 1)], -1)
            a = np.nonzero(l[:int(5 * k)] == i)[0]
            if not len(a):
                continue
            e = np.nonzero(l[a[0]:] != i)[0]
            if not len(e):
                continue
            b = a[0] + e[0]
            j = l[min(b + 2, len(l) - 1)]
            if 0 <= j < i:
                o[m, s] = g * r[b]
    for s in (0, 1):                                                # single jumps are crumbs of a neighbour
        v = o[:, s]
        w = np.array([np.nanmedian(v[max(0, m - 2):m + 3]) if np.isfinite(v[max(0, m - 2):m + 3]).any() else np.nan for m in range(len(v))])
        v[np.abs(v - w) > 3.5] = np.nan
    return o


def ribbon(P, N, Q, M, a, b, r, width=None):
    """matching points of one strand: its line and both edges. a, b: edges seen in the two pictures. How much wider or narrower the
    strand is in the side picture changes only slowly along it, on each side of the line; raw edge points would make it wavy"""
    m = len(P)
    x, pts, seen = np.arange(m), [], 0
    both = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 1.2) & (np.abs(b) > .4)
    both[:3] = False
    q = np.log(np.abs(b) / np.maximum(np.abs(a), 1e-6), where=both, out=np.zeros_like(a))
    w = math.log(width) if width else float(np.median(q[both])) if both.sum() > 4 else 0.
    end = np.clip((m - 1 - x) / (.3 * m), 0, 1)                     # default outline: a leaf with a pointed end
    for j, g in enumerate((-1, 1)):
        ok = np.isfinite(a[:, j])
        h = np.abs(a[:, j]) if ok.all() else np.interp(x, x[ok], np.abs(a[ok, j])) if ok.sum() > 2 else np.full(m, r)
        h = np.minimum(h, np.maximum(np.median(h) * 1.5, r)) * np.where(ok, 1, end)
        k = np.exp(-.5 * ((x[:, None] - x[None]) / 3.) ** 2) * both[None, :, j]
        f = np.exp(np.clip((k @ q[:, j] + .6 * w) / (k.sum(1) + .6), -1.6, 1.6))
        h = np.maximum(h, .8)
        pts += [[*(P[i] + N[i] * g * h[i]), *(Q[i] + M[i] * g * h[i] * f[i]), .01] for i in range(0, m - 1)]
        seen += int(both[:, j].sum())
    pts += [[*P[i], *Q[i], .02] for i in range(0, m - 1, 2)]
    return pts + [[*P[-1], *Q[-1], .001]], seen


def half_widths(inside, P, N, reach=60., step=.25):
    """distance from the middle line to both edges of a shape; inside(points) -> True where the shape is"""
    r, o = np.arange(0, reach, step), np.zeros((len(P), 2))
    for s, g in enumerate((-1, 1)):
        q = P[:, None] + N[:, None] * g * r[None, :, None]
        a = inside(q.reshape(-1, 2)).reshape(len(P), -1)
        o[:, s] = np.where(a.all(1), reach, a.argmin(1) * step)
    return o


def fitted(oc, n, s, front, m=29):
    """matching points of a lock whose two edges are given in the side picture ("sides": [[X, Y] root to tip], [...]]): its own paint is laid from edge to
    edge there, so one lock with one paint serves the whole turn. The edges in the neutral picture are the outline of its finished paint"""
    import cv2
    a, k, off = front['img'][..., 3].astype(np.float32), front.get('res', oc.texels), np.array([front['ox'], front['oy']])
    a = a / 255 if a.max() > 1.5 else a
    def own(q):
        i = np.floor((q - off) * k).astype(int)
        ok = (i >= 0).all(1) & (i[:, 0] < a.shape[1]) & (i[:, 1] < a.shape[0])
        return ok & (a[np.clip(i[:, 1], 0, a.shape[0] - 1), np.clip(i[:, 0], 0, a.shape[1] - 1)] > .3)
    A = np.asarray(front_line(oc, n, s), float)[:, :2]
    e = (A[-1] - A[-2]) / np.linalg.norm(A[-1] - A[-2])             # on to the very tip of the paint
    r = np.arange(0, 12, .25)
    w = own(A[-1] + e * r[:, None])
    A = np.concatenate([A, (A[-1] + e * r[w][-1])[None]]) if w.any() and r[w][-1] > .5 else A
    c = [sample(l, m)[0] for l in s['sides']]
    (P, N), (Q, M) = sample(A, m), sample(s.get('line') or (c[0] + c[1]) / 2, m)
    p = np.concatenate([sample(s['sides'][0], 200)[0], sample(s['sides'][1], 200)[0][::-1]]).astype(np.float32)
    b = half_widths(lambda q: np.array([cv2.pointPolygonTest(p, (float(x), float(y)), False) >= 0 for x, y in q]), Q, M)
    h, x = half_widths(own, P, N), np.arange(m)
    for j in (0, 1):                                                # the root is melted away: as wide as where it is solid
        ok = h[:, j] > .5
        ok[int(.7 * m):] = True
        h[:, j] = np.interp(x, x[ok], h[ok, j])
        for z in (h, b):
            z[:, j] = np.convolve(np.pad(z[:, j], 2, mode='edge'), [.1, .2, .4, .2, .1], 'valid')
    pts = [[*P[i], *Q[i], .004] for i in range(0, m - 1, 2)] + [[*P[-1], *Q[-1], .0005]]
    for j, g in enumerate((-1, 1)):
        pts += [[*(P[i] + N[i] * g * max(h[i, j], .6)), *(Q[i] + M[i] * g * max(b[i, j], .6)), .002] for i in range(m - 1)]
    return pts


def competitors(oc, m):
    """drawing order in a side picture and the strokes of everything that is marked there"""
    from .cut import many
    seeds = {n: [strand_of(m, n)['line']] for n in m.get('strands', {}) if n in oc.at_ and not strand_of(m, n).get('hidden')}
    for n, l in m.get('seeds', {}).items():
        seeds.setdefault(n, []).extend(many(l))
    back = set(m.get('behind', []))
    back |= {q for (n, _), q in oc.twins.items() if n in back}
    o = [n for n in oc.parts if n not in back]
    f = next((i for i, n in enumerate(o) if oc[n]['role'] == 'face'), 0)
    return o[:f] + [n for n in oc.parts if n in back] + o[f:], seeds


def owners(oc, v, m, names, verbose=True):
    """who owns which pixel: in the neutral picture (v None) or in a side picture"""
    from .cut import Cutter, source
    if v is None:
        q = np.concatenate([np.asarray(front_line(oc, n, strand_of(m_, n)), float)[:, :2] for m_ in m for n in names if strand_of(m_, n)])
        C = Cutter(oc, source(oc), None, (*(q.min(0) - 50), *(q.max(0) + 50)), verbose)
    else:
        o, seeds = competitors(oc, m)
        q = np.concatenate([np.asarray(l, float)[:, :2] for s in seeds.values() for l in s])
        C = Cutter(oc, source(oc, v), v, (*(q.min(0) - 50), *(q.max(0) + 50)), verbose, order=o, seeds=seeds)
        C.spec = {n: c for n, c in C.spec.items() if not c.get('twin')}
    C.label()
    return C


def measure(oc, verbose=True):
    """work/views.json: matching points of every strand in every side picture"""
    from . import parts as store
    T, o, S = turns(oc), {}, {}
    T = {v: m for v, m in T.items() if m.get('strands')}
    look = {v: m for v, m in T.items() if m.get('edges', True)}
    names = sorted({n for m in T.values() for n in m['strands'] if n in oc.at_}, key=oc.parts.index)
    if names:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(3) as ex:
            f = ex.submit(owners, oc, None, list(T.values()), names, verbose)
            g = {v: ex.submit(owners, oc, v, m, names, verbose) for v, m in look.items()}
            C0, CV = f.result(), {v: q.result() for v, q in g.items()}
    for v, m in T.items():
        C, o[v], n_own = CV.get(v), {}, 0
        for n in names:
            s = strand_of(m, n)
            if s is None:
                continue
            if s.get('sides'):
                o[v][n] = np.round(fitted(oc, n, s, store.load(oc, [n])[n]), 3).tolist()
                continue
            A = front_line(oc, n, s)
            B = [list(q) for q in s.get('start', [])] + [list(q) for q in s['line']]
            if s.get('tips', True):
                A, B = to_tip(C0, C0.base, n, A), B if s.get('hidden') or C is None else to_tip(C, C.base, n, B)
            (P, N), (Q, M) = sample(A), sample(B)
            see = C is not None and s.get('edges', True) and not s.get('hidden')
            a, b = (outline(C0, C0.base, n, P, N), outline(C, C.base, n, Q, M)) if see else (np.full((len(P), 2), np.nan),) * 2
            pts, k = ribbon(P, N, Q, M, a, b, 7. * oc.unit / 95, s.get('width'))
            n_own += k
            o[v][n] = np.round(pts, 3).tolist()
        if verbose:
            print(f'{v}: {len(o[v])} strands, {n_own} outline points seen in both pictures')
        if C is not None:
            S[v] = C
    json.dump(o, open(oc.data('views.json'), 'w', encoding='utf8'))
    oc.__dict__.pop('_ways', None)
    return S


# ---------------------------------------------------------------------------------------------------- smooth maps from picture to picture
def outside(x, hull):
    """distance of places to a convex outline (its corners in order), 0 inside"""
    a, b = hull, np.roll(hull, -1, 0)
    e = b - a
    t = np.clip(((x[:, None] - a) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-9), 0, 1)
    d = np.linalg.norm(x[:, None] - a - t[..., None] * e, axis=2).min(1)
    c = e[:, 0] * (x[:, None, 1] - a[:, 1]) - e[:, 1] * (x[:, None, 0] - a[:, 0])
    return np.where((c >= 0).all(1) | (c <= 0).all(1), 0, d) if len(hull) > 2 else d


class Warp:
    """thin plate through matching points (rows x, y, X, Y[, smoothing]); far outside the area of the points it goes over into the best
    straight map (only outside: in a wide gap between points this would make a wave)"""

    def __init__(s, pts, unit, soft=.002):
        from scipy.interpolate import RBFInterpolator
        from scipy.spatial import ConvexHull, QhullError
        p = np.asarray([(*q, soft) if len(q) == 4 else q for q in pts], float)
        s.u, A, B, s.src = unit, p[:, :2], p[:, 2:4], None
        s.pts, s.inv = p[:, :5], None
        s.f = RBFInterpolator(A / unit, (B - A) / unit, kernel='thin_plate_spline', smoothing=np.maximum(p[:, 4], 1e-5), degree=1)
        w = 1 / (p[:, 4] + .01)
        X = np.column_stack([A / unit, np.ones(len(A))])
        s.a = np.linalg.solve((X * w[:, None]).T @ X + 1e-6 * np.eye(3), (X * w[:, None]).T @ ((B - A) / unit))
        try:
            s.hull = A[ConvexHull(A).vertices]
        except (QhullError, ValueError):                            # all points on one line
            s.hull = A[[np.argmin(A @ [1, 1e-3]), np.argmax(A @ [1, 1e-3])]]
        s.left = B - s(A)                                          # what the smoothing leaves

    def __call__(s, x):
        x = np.asarray(x, float).reshape(-1, 2)
        d = np.clip((outside(x, s.hull) / s.u - .30) / .45, 0, 1)[:, None]
        return x + (s.f(x / s.u) * (1 - d) + np.column_stack([x / s.u, np.ones(len(x))]) @ s.a * d) * s.u

    def back(s, g):
        """the places that this map carries to g"""
        g = np.asarray(g, float).reshape(-1, 2)
        if s.inv is None:
            s.inv = Warp(np.column_stack([s.pts[:, 2:4], s.pts[:, :2], np.maximum(s.pts[:, 4], .004)]), s.u)
        r = s.inv(g)
        e = np.linalg.norm(g - s(r), axis=1)
        for _ in range(6):                                          # sharpened: the map carries the result back onto its place
            q = r + (g - s(r)) * .8
            d = np.linalg.norm(g - s(q), axis=1)
            r, e = np.where((d < e)[:, None], q, r), np.minimum(d, e)
        return r

    def scale(s, x, h=1.):
        """local 2 x 2 matrix of the map"""
        x = np.asarray(x, float).reshape(-1, 2)
        e = np.array([[h, 0], [0, h]])
        return np.stack([(s(x + q) - s(x - q)) / (2 * h) for q in e], -1)      # [..., out, in]


def maps(oc, v, m, meas):
    """part -> Warp from the neutral picture to the side picture"""
    o, u = {}, oc.unit
    st = meas.get(v, {})
    for n, p in st.items():
        o[n] = Warp(p, u)
    F = {}
    for k, f in m.get('fields', {}).items():
        p = [tuple(q) for q in f.get('pairs', [])]
        for n in pick(oc, f.get('like', [])):
            q = st.get(n, [])
            p += [(*r[:4], .02) for r in q[::3]]
        if len(p) < 4:                                              # strands not measured yet
            continue
        F[k] = Warp(p, u, .002 * float(f.get('soft', 1.)))
        F[k].src = f.get('from')
        for n in pick(oc, f['parts']):
            o[n] = F[k]
    for (n, _), q in oc.twins.items():                              # a twin goes the way of its lock
        if n in o:
            o[q] = o[n]
    return o, F


def way(oc, v, n):
    """how part n gets from the neutral picture to the side picture v: Warp or None"""
    c = oc.__dict__.setdefault('_ways', {})
    if v not in c:
        c[v] = maps(oc, v, turns(oc)[v], _measured(oc))[0]
    return c[v].get(n)


def home(oc, parts):
    """parts cut from a side picture: mesh in that picture, hidden place in the neutral pose"""
    from .cut import resolve
    T, meas, K = turns(oc), _measured(oc), {}
    for n, p in parts.items():
        c = resolve(oc, n)
        if not c or not c.get('home') or c.get('view') not in T:
            continue
        v = c['view']
        w, h = p['img'].shape[1] / p.get('res', oc.texels), p['img'].shape[0] / p.get('res', oc.texels)
        V = p.get('V') or oc.mesh(n, w, h)
        a, b = np.meshgrid(np.linspace(0, 1, V[0]), np.linspace(0, 1, V[1]))
        g = np.stack([a.ravel() * w + p['ox'], b.ravel() * h + p['oy']], 1)
        if isinstance(c['home'], str):                             # inverse of a field or of a strand
            if v not in K:
                K[v] = maps(oc, v, T[v], meas)
            r = (K[v][0][n] if c.get('twin') else K[v][1][c['home']]).back(g)
        else:
            r = Warp(c['home'], oc.unit, .004)(g)
        if oc[n].get('always'):
            r = bent(g, painted(p['img'], V), r, oc.unit, True)
        p.update(V=list(V), rest=r, there=g, seen_in=v)
    return parts


def _measured(oc):
    f = oc.data('views.json')
    return json.load(open(f, encoding='utf8')) if os.path.exists(f) else {}


def prepare(oc):
    """parts whose whole way is given by pictures need no outline rule; strands that bend from picture to picture need a finer mesh"""
    from .cut import resolve
    T, meas = turns(oc), _measured(oc)
    for n in {n for q in meas.values() for n in q if n in oc.at_} | set(oc.twins.values()):
        oc.at_[n]['cell'] = min(oc.at_[n]['cell'], 12)
    for n in oc.parts:                                              # folded up while hidden: size and side of its triangles say nothing at rest
        if (resolve(oc, n) or {}).get('home'):
            oc.at_[n].update(wrap=False, flip=False, cull=0.)
    K = [set(meas.get(v, {})) | {n for f in m.get('fields', {}).values() for n in pick(oc, f['parts'])} for v, m in T.items()]
    K = [set().union(*[k for k, m in zip(K, T.values()) if (m['at'] < 0) == q]) for q in {m['at'] < 0 for m in T.values()}]
    for n in set.intersection(*K) if K else ():
        if n in oc.at_:                                             # the measured file may still know parts that were renamed
            oc.at_[n]['wrap'] = False


# ---------------------------------------------------------------------------------------------------- numbers of the rig
def flat(R, t, plain=False):
    """vertex places turned but neither rolled nor shifted, relative to axis and neck; plain: without turn keyforms"""
    q = R.pose(t)
    z = torch.zeros_like(q['a'])
    q = {**q, 'ro': z, 'rb': z, 'TH': torch.zeros_like(q['TH']), 'TB': torch.zeros_like(q['TB'])}
    d = R.full(R.d0) * torch.stack([R.sg, torch.ones_like(R.sg)], 1)
    rs = torch.zeros(len(t['AngleX']), R.L.Nv, 2, device=D) if plain else R.residual(t)
    return R.place((R.L.rest + d)[None], R.full(R.z)[None], q, rs) - torch.tensor([R.cx, R.ny], device=D)


def carried(R, n, pts, t):
    """places of points painted on part n in pose t"""
    L, i = R.L, R.L.ix[n]
    w, h, a = L.vw[i], L.vh[i], int(L.vo[i])
    p = R(t)[0, a:a + w * h].cpu().numpy().reshape(h, w, 2)
    r = L.rest[a:a + w * h].cpu().numpy().reshape(h, w, 2)
    o = []
    for q in np.asarray(pts, float).reshape(-1, 2):
        u, v = [np.interp(q[c], x, np.arange(len(x))) for c, x in ((0, r[0, :, 0]), (1, r[:, 0, 1]))]
        j, k = min(int(u), w - 2), min(int(v), h - 2)
        f, g = u - j, v - k
        o.append((p[k, j] * (1 - f) + p[k, j + 1] * f) * (1 - g) + (p[k + 1, j] * (1 - f) + p[k + 1, j + 1] * f) * g)
    return np.array(o)


def pose_at(X):
    X = np.atleast_1d(np.asarray(X, float))
    return rest_pose(len(X), AngleX=torch.tensor(X), BodyX=torch.tensor(X / 30))


def pose_of(m, head=False):
    """pose that shows a picture. head: as the head goes with the body in use; else with the body as far round as in the picture"""
    a = min(max(float(m['at']), -30.), 30.)
    return rest_pose(1, AngleX=a, BodyX=a / 30 if head else float(m.get('body', a)) / 30)


def shift_at(s, Y):
    """what a side picture is moved by at its height Y"""
    a, b, y0, y1 = s
    f = np.clip((np.asarray(Y, float) - y0) / (y1 - y0), 0, 1)[..., None]
    return a * (1 - f) + b * f


def shifts(oc, R, T, head=False):
    """what a side picture is moved by to lie over the model: at the neck, at the feet, and both heights in the picture"""
    o = {}
    for v, m in T.items():
        a, b = m['anchor'][:2]
        n = m['anchor'][2] if len(m['anchor']) > 2 else next((q for q in oc.by_role('choker', 'neck') if q in R.L.ix), None)
        s = carried(R, n, [a], pose_of(m, head))[0] - np.asarray(b, float)
        f = m.get('feet')
        o[v] = (s, np.subtract(f[0], f[1]).astype(float), float(b[1]), float(f[1][1])) if f else (s, s, float(b[1]), float(b[1]) + 1)
    return o


def jaw(oc, R, parts, rest, tgt, at):
    """lower half of the turned face. A 45 degree drawing often shows a jaw that is wide and flat at the tip; in motion that reads as a chin that sinks.
    "jaw": {"lift": how far the chin comes up, in parts of eye line to chin (default .025), "shape": file beside oc.json, "base": 0..1 share of that
    shape (default .7)}; null switches all of it off. The shape is measured in a clip that the user gave, never taken from another character:
    {"h": [0 at the eye line ... 1 at the chin], "far": [...], "near": [...]}, way from the middle of the mouth to the far and to the near edge of
    the face turned by 45 degrees, positive towards the near side, in units of eye line to chin"""
    import json
    o, L = oc.c.get('jaw', {}), R.L
    if o is None or not R.stiff:
        return
    face = next((n for n in oc.by_role('face') if n in L.ix), None)
    eyes, lips = [n for n in oc.by_role('iris') if n in L.ix], [n for n in oc.by_role('mouth') if n in L.ix]
    if face is None or len(eyes) < 2 or not lips:
        return
    rng = lambda n: slice(int(L.vo[L.ix[n]]), int(L.vo[L.ix[n] + 1]))
    mid = lambda z, n: (z[rng(n)].min(0) + z[rng(n)].max(0)) / 2
    B = json.load(open(oc.at(o['shape']), encoding='utf8')) if o.get('shape') else None
    H = np.asarray(B['h']) if B else np.linspace(0, 1, 26)
    # outline of the painted face from the front, carried to the turned picture through the mesh of the face
    q, i = rng(face), L.ix[face]
    w, h = L.vw[i], L.vh[i]
    (x, y), (a, b) = L.posi[i], L.szi[i]
    al = L.alp[0, y:y + b, x:x + a].cpu().numpy() > .5
    T = tgt[q].reshape(h, w, 2)
    st = L.st[q].cpu().numpy().reshape(h, w, 2)
    if al.shape[0] < 8:
        return
    r = np.nonzero(al.any(1))[0]
    E = [[], []]
    for y_ in r[::max(1, len(r) // 160)]:
        c = np.nonzero(al[y_])[0]
        for s, x_ in enumerate((c[0], c[-1])):
            u, v = np.interp((x_ + .5) / a, st[0, :, 0], np.arange(w)), np.interp((y_ + .5) / b, st[:, 0, 1], np.arange(h))
            m, n = min(int(u), w - 2), min(int(v), h - 2)
            f, g = u - m, v - n
            E[s].append((T[n, m] * (1 - f) + T[n, m + 1] * f) * (1 - g) + (T[n + 1, m] * (1 - f) + T[n + 1, m + 1] * f) * g)
    E = [np.asarray(e) for e in E]
    eye, chin = np.mean([mid(tgt, n)[1] for n in eyes]), max(e[:, 1].max() for e in E)
    u, sg, mx = chin - eye, np.sign(at), mid(tgt, lips[0])[0]
    line = []
    for e in E:                                                     # x of both edges by height
        k = np.argsort(e[:, 1])
        line.append(np.interp(eye + H * u, e[k, 1], e[k, 0]))
    far, near = (line[1], line[0]) if sg > 0 else (line[0], line[1])
    ease = lambda z: np.clip(z, 0, 1) ** 2 * (3 - 2 * np.clip(z, 0, 1))
    k = float(o.get('base', .7)) * ease((H - .45) / .3)
    df, dn = (k * (mx - sg * np.asarray(B[q]) * u - e) for q, e in (('far', far), ('near', near))) if B else (0 * H, 0 * H)
    p = tgt[q]
    hh = (p[:, 1] - eye) / u
    g = lambda z: np.interp(hh, H, z)
    F, N = g(far), g(near)
    wide = np.where(np.abs(N - F) < .12 * u, np.sign(N - F + 1e-9) * .12 * u, N - F)
    f = np.clip((p[:, 0] - F) / wide, 0, 1)
    dx = g(df) * (1 - f) + g(dn) * f
    dy = -float(o.get('lift', .025)) * u * ease((hh - .55) / .4)
    tgt[q] = p + np.stack([dx, dy], 1)


def lower(oc, R, rest, P, tgt, has):
    """everything below the belt, after the side pictures: every part for itself bends there against its neighbours. "lower": {"with": ["Belt", ...]}.
    The skirt is locked to the belt: every slat goes with the point of the belt it hangs from and keeps its form. The legs are rods between hips and
    floor (legs.py). The tail sits behind the hips: it comes round on the other side"""
    from .sway import waist_map
    from .cut import resolve
    from .legs import Legs
    L, o = R.L, oc.c.get('lower') or {}
    mine = [n for n in L.ix if oc[n]['block']]
    on = [n for n in pick(oc, o.get('with', [])) if n in L.ix] if o else []
    if not R.stiff or not mine or not on:
        return
    rng = lambda n: slice(int(L.vo[L.ix[n]]), int(L.vo[L.ix[n] + 1]))
    b = np.concatenate([np.arange(rng(n).start, rng(n).stop) for n in on[:1]])
    x, d = (rest[b, 0] - R.cx) / oc.unit, tgt[b] - rest[b]
    A = np.stack([np.ones_like(x), x, x ** 2, x ** 3], 1)
    c = np.linalg.solve(A.T @ A + 1e-3 * np.eye(4), A.T @ d)        # way of the belt along its length
    lo, hi = x.min(), x.max()
    way = lambda v: np.stack([np.ones_like(v), v, v ** 2, v ** 3], -1) @ c
    dx, dy = way(np.zeros(1))[0]
    s = float((way(np.array([hi]))[0, 0] - way(np.array([lo]))[0, 0]) / ((hi - lo) * oc.unit))      # change of the width
    sg = np.sign(dx) if abs(dx) > 1 else 0.
    def on_belt(u):                                                 # straight on beyond both ends of the belt
        e = np.clip(u, lo, hi)
        return way(e) + (u - e)[:, None] * (way(e + .01) - way(e - .01)) / .02
    hang = waist_map([resolve(oc, n)['slat'] for n in mine if (oc[n].get('cut') or {}).get('slat')], oc)
    def hips(v):                                                    # with the point of the belt it hangs from, one smooth map: no gap opens between two slats
        w = hang(v) if hang else R.cx + 0 * v[:, 0]
        return v + (on_belt((w - R.cx) / oc.unit) if hang else np.array([[dx, dy]])) + np.stack([.3 * s * (v[:, 0] - w), 0 * w], 1)
    for n in mine:
        q = rng(n)
        if oc[n]['role'] == 'animaltail':
            tgt[q] = rest[q] + [dx - .25 * oc.unit * sg, dy]
        elif oc[n]['role'] == 'skirt':
            tgt[q] = hips(rest[q])
        has[q] = True
    legs = Legs(R)
    if legs.leg:
        e, m = way(np.array([lo, hi])), .5 * (lo + hi)               # the middle of the belt comes round further than its two ends; the outline of the legs goes with the ends
        ends = lambda v: v + e.mean(0) + ((v[:, 0] - R.cx) / oc.unit - m)[:, None] * (e[1] - e[0]) / (hi - lo)
        legs.turned(tgt, ends, float(e[:, 0].mean()), s, -1. if dx < 0 else 1.)


def upright(oc, R, rest, tgt, has):
    """a turned drawing stands with its hips pushed forward or back under the neck. A model whose feet stay in place would lean on its legs then, so
    the body goes down from the neck with only a part of that offset ("lower": {"keep": 0..1}, default .35): the higher rows of the body
    slide, nothing changes its form"""
    L, o = R.L, oc.c.get('lower') or {}
    on = [n for n in pick(oc, o.get('with', [])) if n in L.ix] if o else []
    top = [n for n in L.ix if oc[n]['pole'] and oc[n]['role'] == 'neck']
    if not R.stiff or not on or not top:
        return
    idx = lambda l: np.concatenate([np.arange(int(L.vo[L.ix[n]]), int(L.vo[L.ix[n] + 1])) for n in l])
    b, c = idx(on), idx(top)
    c = c[rest[c, 1] > np.median(rest[c, 1])]                       # lower half of the neck
    dn = float(np.median(tgt[c, 0] - rest[c, 0]))
    x, d = rest[b, 0] - R.cx, tgt[b, 0] - rest[b, 0]
    db = float(np.linalg.lstsq(np.stack([x, np.ones(len(b))], 1), d, rcond=None)[0][1])
    m = R.prof.cpu().numpy()[:, 2]
    y0, y1 = float(rest[c, 1].max()), float(rest[b, 1].mean())
    want = dn * float(m[2] / max(m[0], 1e-6)) + float(o.get('keep', .35)) * (db - dn)
    w = np.clip((rest[:, 1] - y0) / (y1 - y0), 0, 1)
    body = np.zeros(L.Nv, bool)
    body[idx([n for n in L.ix if oc[n]['follow'] in ('body', 'arm') and not oc[n]['pole']])] = True
    tgt[body, 0] += ((want - db) * w * w * (3 - 2 * w))[body]


def feature(oc, n):
    """eye, brow or mouth: what moves together in an expression"""
    return next((c for c in ('eye', 'brow', 'mouth') if c in oc[n]['expr']), 'eye')


def linear(x, y, prior, r):
    """best straight 2 x 2 map x -> y; a direction in which x reaches less than about r stays with the prior"""
    x, y = x - x.mean(0), y - y.mean(0)
    k = len(x) * r * r
    return np.linalg.solve(x.T @ x + k * np.eye(2), (y.T @ x + k * prior).T).T


def path(U, data, at):
    """way of head points through several pictures. U: rest places relative to the axis; data: (angle, places, seen) per picture; at: angles wanted.
    A solid head gives x = u cos a + z sin a. What the drawings add goes into two slow waves; the less a point is seen, the more it stays solid.
    -> places per angle, depth"""
    B = lambda a: np.array([math.sin(a), 1 - math.cos(a), math.sin(2 * a), 1 - math.cos(2 * a)])
    K = np.array([B(a) for a in at])
    G, Z = np.zeros((len(at), len(U), 2)), np.zeros(len(U))
    code = sum((h.astype(int) << i) for i, (_, _, h) in enumerate(data))
    for c in np.unique(code):
        j, on = np.nonzero(code == c)[0], [i for i in range(len(data)) if c >> i & 1]
        A = np.array([B(data[i][0]) for i in on])
        for q in (0, 1):
            p = np.stack([np.zeros(len(j)), -U[j, 0] if q == 0 else 0 * U[j, 0], *[np.zeros(len(j))] * 2])      # solid head
            w = np.diag([.002, .05, .3, .3]) * .02                  # depth is free, waves are dear
            y = np.stack([data[i][1][j, q] - U[j, q] for i in on])
            c_ = p + np.linalg.solve(A.T @ A + w, A.T @ (y - A @ p))
            G[:, j, q] = U[j, q] + K @ c_
        f = G[:, j, 0] - U[j, 0] * np.cos(at)[:, None]
        Z[j] = (np.sin(at)[:, None] * f).sum(0) / (np.sin(at) ** 2).sum()
    return G, Z


def edge(G, s, w, at, eps=.006, soft=4.):
    """the outline of a turned face: what lies beyond the outermost point of a row stays there and does not fold back over the face"""
    for k, a in enumerate(at):
        d = 1 if a > 0 else -1
        x, y = [G[k, s, q].reshape(-1, w)[:, ::d] for q in (0, 1)]
        l = eps * np.arange(w)[None] * 2.
        v = d * x - l
        m = np.maximum.accumulate(v, 1)
        j = np.maximum.accumulate(np.where(v >= m, np.arange(w)[None], 0), 1)      # the column where the row turns away: the rest folds up on this point
        G[k, s, 0] = (d * (m + l))[:, ::d].ravel()
        c = np.clip((m - v) / soft, 0, 1)                           # little by little: two outermost points of nearly the same reach must not take turns
        c = c * c * (3 - 2 * c)
        G[k, s, 1] = (y * (1 - c) + np.take_along_axis(y, j, 1) * c)[:, ::d].ravel()


def bent(q, w, y, unit, cubic=False):
    """places y of the points q as one smooth bend of the whole piece: weighted fit, higher terms held down. w: how much paint is at each point"""
    m = (q * w[:, None]).sum(0) / w.sum()
    u = (q - m) / unit
    a, b = u.T
    X, h = [np.ones(len(u)), a, b, a * a, a * b, b * b], [1e-9, 1e-7, 1e-7, 1e-3, 1e-3, 1e-3] if cubic else [1e-9, 1e-6, 1e-6, 7e-3, 7e-3, 7e-3]
    if cubic:
        X, h = X + [a ** 3, a * a * b, a * b * b, b ** 3], h + [2e-3] * 4
    X = np.column_stack(X)
    return X @ np.linalg.solve((X * w[:, None]).T @ X + np.diag(h) * w.sum(), (X * w[:, None]).T @ y)


def painted(img, V):
    """share of paint around every mesh point"""
    a = np.asarray(img[..., 3], np.float32)
    a = a / 255 if a.max() > 1.5 else a
    import cv2
    return np.maximum(cv2.resize(a, (max(V[0], 2), max(V[1], 2)), interpolation=cv2.INTER_AREA).ravel(), .01)


def stiffen(oc, R, T, parts, G):
    """a twin is shown only near its own picture. On the way there it keeps the shape it was drawn with: moved, turned, stretched and slightly bent as a
    whole, instead of following every bump in the map of its lock"""
    L, twins = R.L, set(oc.twins.values())
    for n in L.ix:
        v = parts[n].get('seen_in')
        if v not in T or not (n in twins or oc[n].get('always')):
            continue
        s = slice(int(L.vo[L.ix[n]]), int(L.vo[L.ix[n] + 1]))
        q, w, at, al = np.asarray(parts[n]['there'], float), painted(parts[n]['img'], parts[n]['V']), float(T[v]['at']), bool(oc[n].get('always'))
        st = strand_of(T[v], next((o for (o, u), t in oc.twins.items() if t == n and u == v), None))      # the root stays on its spot of the head
        if st:
            r = np.linalg.norm(q - np.asarray((st.get('start') or st['line'])[0], float)[:2], axis=1)
            near = np.exp(-(r / 5.) ** 2) + 1e-9 * (r == r.min())
            hold = np.exp(-(r / (.3 * max(r[w > .3].max(initial=1.), 1.))) ** 2)[:, None]
        for k, a in enumerate(KNOTS):
            if (al and a != at and (n in twins or a * at > 0)) or (a * at > 0 and abs(a) < abs(at) - .01):
                g = bent(q, w, G[k, s], oc.unit, al)
                G[k, s] = g + hold * ((G[k, s] - g) * near[:, None]).sum(0) / near.sum() if st else g


def bend(oc, R, T, G, new, rest):
    """shape of the face between two pictures. In a 45 degree drawing the nose is a dot well inside the far cheek, in the profile it is the outermost point:
    even motion from one to the other lets the cheek cover the nose for most of the way, and the outline is one round arc. A drawn model lets the
    tip of the nose break the outline early, with a dent at the bridge above it and the cheek dropping behind.
    "bend": {"20": [[x, y, out, down], ...], "25": [...]}: correction at that slider value (a multiple of 5) at places x, y of the neutral face, px outwards in
    the direction of the turn and px down; given for a turn to the viewer's left, the other side is its mirror image"""
    o = oc.c.get('bend')
    if not o:
        return
    L, names = R.L, set()
    for m in T.values():
        for f in m.get('fields', {}).values():
            p = pick(oc, f['parts'])
            if any(oc[n]['role'] in ('face', 'nose', 'noseline', 'mark', 'lash', 'brow') for n in p):
                names |= set(p)
    v = np.zeros(L.Nv, bool)
    for n in names:
        if n in L.ix:
            v[int(L.vo[L.ix[n]]):int(L.vo[L.ix[n] + 1])] = True
    v &= new
    for s, p in o.items():
        p = np.asarray(p, float)
        for k, a in enumerate(KNOTS):
            if abs(a) != float(s):
                continue
            g = 1. if a > 0 else -1.
            x = rest[v].copy()
            if g > 0:
                x[:, 0] = 2 * oc.cx - x[:, 0]
            d = Warp(np.column_stack([p[:, :2], p[:, 0] - p[:, 2], p[:, 1] + p[:, 3]]), oc.unit)(x) - x
            G[k, v, 0] -= g * d[:, 0]
            G[k, v, 1] += d[:, 1]


def inside(oc, R, G, new, at):
    """far eye, brow, mouth and marks end at the outline of the turned face; lashes may stick out a little"""
    L = R.L
    f = next((n for n in oc.by_role('face') if n in L.ix), None)
    if f is None:
        return
    s, w = slice(int(L.vo[L.ix[f]]), int(L.vo[L.ix[f] + 1])), L.vw[L.ix[f]]
    (x, y), (W, H), st = L.posi[L.ix[f]], L.szi[L.ix[f]], L.st[slice(int(L.vo[L.ix[f]]), int(L.vo[L.ix[f] + 1]))].cpu().numpy()
    al = L.alp[0, y:y + H, x:x + W].cpu().numpy() > .5
    on = al[np.clip((st[:, 1] * H).astype(int), 0, H - 1), np.clip((st[:, 0] * W).astype(int), 0, W - 1)].reshape(-1, w)
    on[:, w // 2] = True
    M = [n for n in L.ix if oc[n]['expr'] or oc[n]['role'] in ('mark', 'blush', 'noseline', 'nose')]
    for k, a in enumerate(at):
        g = 1. if a > 0 else -1.
        X = np.where(on, G[k, s, 0].reshape(-1, w) * g, -1e9)
        j = X.argmax(1)
        ex, ey = X.max(1), G[k, s, 1].reshape(-1, w)[np.arange(len(j)), j]
        o = np.argsort(ey)
        for n in M:
            r = slice(int(L.vo[L.ix[n]]), int(L.vo[L.ix[n] + 1]))
            if not new[r].all():
                continue
            out = {'lash': 4., 'lashshut': 4., 'noseline': 0., 'nose': 0.}.get(oc[n]['role'], -1.) * oc.unit / 95
            e = np.interp(G[k, r, 1], ey[o], ex[o]) + out
            G[k, r, 0] = np.minimum(G[k, r, 0] * g, e) * g


def solve(oc, R, parts, verbose=True):
    """turn keyforms, depth and local scale of all marked parts"""
    T, meas, L = turns(oc), _measured(oc), R.L
    T = {v: m for v, m in T.items() if m.get('anchor')}
    if not T:
        return {}
    sh, sh_h = shifts(oc, R, T), shifts(oc, R, T, True)
    X = {-1: None, 1: None}
    rest = (L.rest + R.full(R.d0) * torch.stack([R.sg, torch.ones_like(R.sg)], 1)).cpu().numpy().astype(float)
    hd = R.head.cpu().numpy() > 0
    yaw = lambda at: float(R.yaw(torch.tensor([min(abs(at), 30.)], device=D), R.yk)[0]) * max(1., abs(at) / 30) * (1 if at > 0 else -1)
    first = {g: min((v for v, m in T.items() if (m['at'] > 0) == (g > 0)), key=lambda v: abs(T[v]['at']), default=None) for g in (-1, 1)}
    more = []
    np_ = lambda q: q.cpu().numpy().astype(float)
    for v, m in T.items():
        t, th = pose_of(m), pose_of(m, True)
        P, F = [np.where(hd[:, None], a, b) for a, b in ((np_(R(th)[0]), np_(R(t)[0])), (np_(flat(R, th)[0]), np_(flat(R, t)[0])))]
        W, _ = maps(oc, v, m, meas)
        tgt, has = P.copy(), np.zeros(L.Nv, bool)
        for n, i in L.ix.items():
            s = slice(int(L.vo[i]), int(L.vo[i + 1]))
            if oc[n]['pole']:                                       # carried by the body as it is, whatever the pictures show
                continue
            if parts[n].get('seen_in') == v:
                q = np.asarray(parts[n]['there'], float)
            elif n in W and W[n].src in (None, parts[n].get('seen_in')):
                q = W[n](rest[s] if W[n].src is None else np.asarray(parts[n]['there'], float))
            else:
                continue
            tgt[s], has[s] = q + shift_at((sh_h if hd[s].any() else sh)[v], q[:, 1]), True
        if v in first.values():
            jaw(oc, R, parts, rest, tgt, m['at'])
            upright(oc, R, rest, tgt, has)
            lower(oc, R, rest, P, tgt, has)
        q, qh = R.pose(t), R.pose(th)
        h, w3 = R.head.cpu().numpy(), (R.pw @ R.prof).cpu().numpy()
        ro, rb = float(qh['ro'][0]), float(q['rb'][0]) * w3[:, 1]
        rot = lambda a: np.stack([np.stack([np.cos(a), -np.sin(a)], -1), np.stack([np.sin(a), np.cos(a)], -1)], -2)
        M = rot(np.full(L.Nv, ro)) * h[:, None, None] + rot(rb) * (1 - h)[:, None, None]
        Mi = np.linalg.inv(M)
        d = dict(F=F + np.einsum('nij,nj->ni', Mi, tgt - P), has=has, at=m['at'], m=m)
        if v in first.values():
            X[1 if m['at'] > 0 else -1] = d
        more.append(d)
    t = pose_at(KNOTS)
    q = R.pose(t)
    h, w3 = R.head.cpu().numpy(), (R.pw @ R.prof).cpu().numpy()
    ang = lambda q_: (q_['a'][:, None] * R.head[None] + q_['b'][:, None] * torch.tensor(w3[:, 0], device=D)[None] * (1 - R.head)[None]).cpu().numpy().astype(float)
    ak = ang(q)                                                      # turn angle of every vertex at every knot
    U = rest - [R.cx, R.ny]
    one = X[-1] or X[1]
    nov = np.zeros(L.Nv, bool)
    lo, hi = X[-1] or dict(F=None, has=nov, at=-30), X[1] or dict(F=None, has=nov, at=30)
    def share(m):
        """sine and versine of the way to the picture, 1 at the picture"""
        A = np.maximum(np.abs(ang(R.pose(pose_of(m))))[0], math.radians(6))
        f = np.maximum(np.abs(ak), np.abs(np.array(KNOTS))[:, None] / 30 * math.radians(6)) * np.sign(np.array(KNOTS))[:, None]
        return np.sin(f) / np.sin(A), (1 - np.cos(f)) / (1 - np.cos(A)), A
    s1, c1, A = share(one['m'])
    both, new = lo['has'] & hi['has'], lo['has'] | hi['has']
    Z = np.zeros((L.Nv, 2))
    G = np.zeros((len(KNOTS), L.Nv, 2))
    if both.any():
        o, e = (hi['F'] - lo['F']) / 2, (hi['F'] + lo['F']) / 2 - U
        G[:, both] = U[both] + s1[:, both, None] * o[both] + c1[:, both, None] * e[both]
        Z[both] = o[both]
    for s, d in ((-1, lo), (1, hi)):
        q_ = d['has'] & ~both
        if q_.any():                                                # seen in one picture only: straight way as a point at that depth
            o = s * (d['F'] - U * np.stack([np.cos(A), np.ones_like(A)], 1))
            G[:, q_] = (U * [0, 1] + s1[..., None] * o)[:, q_] + (U[:, :1] * [1, 0] * np.cos(np.abs(ak))[..., None])[:, q_]
            Z[q_] = o[q_]
    if len(more) > 2:
        for d in more:
            new = new | d['has']
        i = hd & new
        G[:, i], Z[i, 0] = path(U[i], [(yaw(d['at']), d['F'][i], d['has'][i]) for d in more], np.array([yaw(k) for k in KNOTS]))
        Z[i, 0] *= np.sin(A[i])
        bend(oc, R, T, G, new, rest)
        stiffen(oc, R, T, parts, G)
        for n in oc.by_role('face'):
            if n in L.ix:
                edge(G, slice(int(L.vo[L.ix[n]]), int(L.vo[L.ix[n] + 1])), L.vw[L.ix[n]], KNOTS)
        inside(oc, R, G, new, KNOTS)
    # depth from the way sideways, kept within reason; the rest of the way becomes keyforms
    fv = R.fv.cpu().numpy()
    sel = new[fv]
    z0 = R.z.cpu().numpy().astype(float)
    z1 = Z[fv, 0] / np.sin(A[fv])
    if R.stiff:                                                     # the nod is a turn of a solid head: it needs the depth the pictures tell, also for hair at the back
        z1 = np.where(hd[fv], np.clip(z1, -1.6 * oc.unit, 1.4 * oc.unit), np.clip(z1, z0 - .7 * oc.unit, z0 + .7 * oc.unit))
    else:
        z1 = np.clip(z1, z0 - .7 * oc.unit, z0 + .7 * oc.unit)
    R.z.copy_(torch.tensor(np.where(sel, z1, z0), device=D, dtype=torch.float32))
    E = (torch.tensor(G, device=D, dtype=torch.float32) - flat(R, t, plain=True)).cpu().numpy()[:, fv]
    Rk = R.Rk.cpu().numpy()
    Rk[sel] = E.transpose(1, 0, 2)[sel]
    R.Rk.copy_(torch.tensor(Rk, device=D))
    # local scale for lids, gaze and mouth: one for the whole feature. Point by point it would come from places beside the marks, where the
    # map only guesses: lashes break up when the eye closes, and a frown goes flat
    J, sets = np.zeros((L.Nv, len(KNOTS), 4)), {}
    for n in L.ix:
        s = slice(int(L.vo[L.ix[n]]), int(L.vo[L.ix[n] + 1]))
        if hd[s].all() and new[s].all() and (oc[n]['expr'] or set(oc[n]['sway']) & LOCAL):
            sets.setdefault((feature(oc, n), side(n)), []).append(s)
    ah = [yaw(k) for k in KNOTS]
    for l in sets.values():
        i = np.concatenate([np.arange(s.start, s.stop) for s in l])
        for k, a in enumerate(ah):
            Q = linear(U[i], G[k, i], np.diag([math.cos(a), 1.]), .1 * oc.unit)
            Q[:, 0] /= max(math.cos(a), .12)
            J[i, k] = np.clip(Q[0, 0], .05, 6.) - 1, np.clip(Q[0, 1], -1, 1), np.clip(Q[1, 0], -1.5, 1.5), np.clip(Q[1, 1], .6, 1.4) - 1
    R.J.copy_(torch.tensor(J[fv], device=D, dtype=torch.float32))
    R.side = sh
    if verbose:
        print('side pictures:', '; '.join(f'{v} at {m["at"]:+g}' for v, m in T.items()), f'- {int(sum(both[int(a)] for a in L.vo[:-1]))} of {L.N} parts follow both,',
              f'{int(sum((new & ~both)[int(a)] for a in L.vo[:-1]))} one')
    return sh


# ---------------------------------------------------------------------------------------------------- looking at it
def reach(oc, R, T, v):
    """which slider value of a model without marks turns the face like the picture: [slider, what is left in px]"""
    m = T[v]
    f = next((q for q in m['fields'].values() if any(oc[n]['role'] == 'face' for n in pick(oc, q['parts']))), None)
    n = oc.by_role('face')[0]
    p = np.asarray([q[:4] for q in f['pairs']], float)
    p = p[np.abs(p[:, 0] - oc.cx) < .75 * oc.unit]
    o = []
    for s in np.arange(4, 30.1, 1):
        q = carried(R, n, p[:, :2], pose_at(math.copysign(s, m['at'])))
        d = q - p[:, 2:4]
        o.append((np.sqrt(((d - np.median(d, 0)) ** 2).sum(1)).mean(), s))
    return [min(o)[1], round(min(o)[0], 2)]


def folded(R, X, share=.02):
    """parts with painted triangles that turn over at slider X (count)"""
    P = R(pose_at(X))[0]
    q = P[R.L.tri]
    a = ((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (q[:, 2, 0] - q[:, 0, 0])) * R.L.sg0 / R.L.ar0
    b = (a < share)
    n = torch.bincount(R.L.tp[b], minlength=R.L.N).tolist()
    return {R.L.names[i]: c for i, c in enumerate(n) if c}


def reference(oc, v, shift, box, k, bg):
    """the side picture laid over the model's place, same framing as build.shot"""
    import cv2
    from .cut import source
    from .picture import over
    s, n = source(oc, v).astype(np.float32), oc.texels
    s = s / 255 if s.max() > 1.5 else s
    q = np.dstack([s[..., :3] * s[..., 3:], s[..., 3:]])
    W, H = int(round((box[2] - box[0]) * k)), int(round((box[3] - box[1]) * k))
    f = n / k                                                       # texels per output px
    q = cv2.GaussianBlur(q, (0, 0), .35 * f) if f > 1.2 else q
    x, y = np.meshgrid((np.arange(W) + .5) / k + box[0], (np.arange(H) + .5) / k + box[1])
    Y = y - shift[0][1]
    for _ in range(3):
        d = shift_at(shift, Y)
        Y = y - d[..., 1]
    x, y = x - d[..., 0], Y
    q = cv2.remap(q, (x * n - .5).astype(np.float32), (y * n - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return q[..., :3] + (1 - q[..., 3:]) * np.array(bg, np.float32)
