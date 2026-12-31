"""Motion template: what a rig fitted to clips knows about turning, nodding, blinking, talking and swaying, written so that it
can be used on another character. measure() reads a fitted rig, apply() gives a new rig its first numbers.

Everything is kept in the character's own proportions:
  head   U = (x - axis) / unit, V = (y - eye line) / (chin - eye line) below the eyes, / unit above them, Z = depth / unit
  eyes   s, t = place in the box of the open eye white (0..1)
  mouth  place from the mouth centre in mouth widths
  hair   q = 0 at the root .. 1 at the tip of a strand, sway across and along the strand in strand lengths
All fields are written for the viewer's left half; the right half is the mirror image."""
import base64, itertools, json, math
import numpy as np
import torch
from .config import base, side
from .render import D
from .rig import Rig, KL, NE, EXKEYS, NK, KX
from .sway import places, set_hair, slats
from .rig import wide

CLASS = dict(face='face', mark='face', hairshade='face', white='eye', iris='eye', shine='eye', lash='eye', lashlow='eye', lashshut='eye', crease='eye', brow='brow', nose='nose', noseline='nose',
             blush='face', mouth='mouth', mouthin='mouth', tongueout='mouth', tongue='mouth', teeth='mouth', lip='mouth', lipshade='mouth', mouthpout='mouth', fringe='front', bang='front', sidelock='lock', crown='crown', flick='flick', hang='hang',
             backhair='back', nape='nape', ear='ear', pigtail='tail', hairtie='tie', lens='glasses', glass='glasses', glint='glasses', bridge='glasses', hairpin='pin')
BODY = dict(torso='torso', garment='torso', piece='torso', cord='torso', hanging='torso', hoodrim='hood', hoodback='hoodback', arm='arm', hand='arm', skirt='skirt', leg='leg', neck='neck', choker='choker')
HAIR = ('fringe', 'bang', 'sidelock', 'crown', 'flick', 'hang', 'backhair', 'nape', 'pigtail', 'hairtie')
ROOTED = ('sidelock', 'flick', 'hang', 'backhair')
EYE = ('white', 'iris', 'lash', 'lashlow', 'lashshut', 'crease')
KX12 = [k for k in KX if k]


def poly(X, d):
    """all products of the columns of X up to total degree d"""
    o = [np.prod([X[:, i] ** e for i, e in enumerate(p)], 0) * np.ones(len(X)) for p in itertools.product(range(d + 1), repeat=X.shape[1]) if sum(p) <= d]
    return np.stack(o, 1)


class Field:
    """ridge fit of values over places; places outside the measured range take the value at its edge"""

    def __init__(s, c=None, deg=2, lo=None, hi=None):
        s.c, s.deg, s.lo, s.hi = c, deg, lo, hi

    @classmethod
    def fit(cls, X, Y, w=None, deg=2, ridge=1e-3, margin=.08):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        s = cls(deg=deg, lo=X.min(0) - margin, hi=X.max(0) + margin)
        w = np.ones(len(X)) if w is None else np.asarray(w, float)
        B = poly(X, deg)
        A = B * w[:, None]
        s.c = np.linalg.solve(A.T @ A + ridge * (w ** 2).sum() * np.eye(B.shape[1]), A.T @ (Y.reshape(len(Y), -1) * w[:, None])).reshape((B.shape[1],) + Y.shape[1:])
        s.rms = float(np.sqrt(((Y - s(X)) ** 2).mean()))
        return s

    def __call__(s, X):
        return np.tensordot(poly(np.clip(np.asarray(X, float), s.lo, s.hi), s.deg), s.c, 1)

    def pack(s):
        return dict(deg=s.deg, c=np.round(s.c, 5).tolist(), lo=np.round(s.lo, 4).tolist(), hi=np.round(s.hi, 4).tolist())

    @classmethod
    def unpack(cls, d):
        return cls(np.array(d['c']), d['deg'], np.array(d['lo']), np.array(d['hi']))


class Grid:
    """values on a regular grid over the face (U, V), for shapes a smooth field cannot hold: the profile with nose, lips and chin"""

    def __init__(s, a, u, v):
        s.a, s.u, s.v = a, u, v                                   # a: rows, columns, values

    @classmethod
    def fit(cls, X, Y, u=np.linspace(-1.25, 1.25, 27), v=np.linspace(-1.65, 1.05, 28)):
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        g = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2)
        a = LinearNDInterpolator(X, Y)(g)
        a = np.where(np.isfinite(a), a, NearestNDInterpolator(X, Y)(g))
        return cls(a.reshape(len(v), len(u), -1), u, v)

    def __call__(s, X):
        X = np.asarray(X, float)
        i, j = np.clip((X[:, 1] - s.v[0]) / (s.v[1] - s.v[0]), 0, len(s.v) - 1.001), np.clip((X[:, 0] - s.u[0]) / (s.u[1] - s.u[0]), 0, len(s.u) - 1.001)
        a, b = i.astype(int), j.astype(int)
        p, q = (i - a)[:, None], (j - b)[:, None]
        return s.a[a, b] * (1 - p) * (1 - q) + s.a[a + 1, b] * p * (1 - q) + s.a[a, b + 1] * (1 - p) * q + s.a[a + 1, b + 1] * p * q

    def pack(s):
        return dict(shape=s.a.shape, u=[s.u[0], s.u[-1]], v=[s.v[0], s.v[-1]], f16=base64.b64encode(s.a.astype('<f2').tobytes()).decode())

    @classmethod
    def unpack(cls, d):
        a = np.frombuffer(base64.b64decode(d['f16']), '<f2').astype(float).reshape(d['shape'])
        return cls(a, np.linspace(*d['u'], d['shape'][1]), np.linspace(*d['v'], d['shape'][0]))


def head_uv(oc, x, y):
    e, c = oc.marks['eye'], oc.marks['chin']
    return np.stack([(x - oc.cx) / oc.unit, np.where(y > e, (y - e) / (c - e), (y - e) / oc.unit)], 1)


def body_uv(oc, x, y):
    """sideways in shoulder half-widths' stand-in (unit), height as number of the profile knot"""
    return np.stack([(x - oc.cx) / oc.bu, np.interp(y, oc.heights, np.arange(len(oc.heights)))], 1)


def paint_box(p, t=.5):
    """box of the painted area of a part in canonical px"""
    if p.get('box') is not None:
        return np.asarray(p['box'], float)
    a = np.asarray(p['img'])[..., 3]
    a = a / 255 if a.max() > 1.5 else a
    r = p.get('res') or 4
    y, x = np.nonzero(a > t)
    return np.array([p['ox'] + x.min() / r, p['oy'] + y.min() / r, p['ox'] + (x.max() + 1) / r, p['oy'] + (y.max() + 1) / r])


def strand(oc, name, pts, root=None, tip=None):
    """root and tip of a strand (root: the end nearest the scalp), its length, direction and q of every point"""
    pts = np.asarray(pts, float)
    c = np.array([oc.cx, oc.hy - .5 * oc.unit])
    if root is None:
        d = np.linalg.norm(pts - c, axis=1)
        root = pts[d <= np.quantile(d, .12)].mean(0)
    root = np.asarray(root, float)
    if tip is None:
        d = np.linalg.norm(pts - root, axis=1)
        tip = pts[d >= np.quantile(d, .92)].mean(0)
    v = np.asarray(tip, float) - root
    n = max(np.linalg.norm(v), 1e-6)
    v = v / n
    return dict(root=root, tip=np.asarray(tip, float), n=n, v=v, q=np.clip((pts - root) @ v / n, 0, 1.15))


def rig_places(R, sl):
    x = (R.L.rest[R.fv][sl] + R.d0[sl]).cpu().numpy().astype(float)
    return x[:, 0], x[:, 1]


MR = np.array([-1., 1.])                                   # mirror of an offset


def measure(R, parts):
    """fitted rig -> template (plain numbers, json)"""
    oc, u = R.oc, R.oc.unit
    np_ = lambda t: t.cpu().numpy().astype(float)
    sl_ = R.slices()
    a = np.sin(np_(Rig.yaw(torch.tensor(KX12, device=D), R.yk)))
    ab = np.sin(np_(Rig.yaw(torch.tensor(KX12, device=D), R.bk)))
    T = dict(source=oc.name, glob={k: np_(getattr(R, k) / (u if k in ('TH', 'TB') else 1)).round(5).tolist() for k in ('yk', 'bk', 'pit', 'rh', 'rb', 'TH', 'TB', 'prof')})
    # depth that explains the turn best, per kind of part; what is left goes into one smooth field over the whole head
    fc, depth, fx, fr, fy, fw, body, sway, breath, arm, eyes, tb = [], {}, [], [], [], [], {}, {}, [], [], {}, {}
    for n, (sl, w, h) in sl_.items():
        at, r = oc[n], oc[n]['role']
        x, y = rig_places(R, sl)
        z, rk, ry, S = np_(R.z[sl]), np_(R.Rk[sl]), np_(R.Ry[sl]), np_((R.S * R.smask[..., None])[sl])
        w1 = np.full(len(x), 1 / math.sqrt(len(x)))
        if r == 'face':
            q = head_uv(oc, x, y)
            one = lambda z, rk, ry: np.concatenate([z[:, None] / u, rk.reshape(len(z), -1) / u, ry.reshape(len(z), -1) / u], 1)
            G = Grid.fit(q, one(z, rk, ry))
            m = Grid.fit(q * [-1, 1], one(z, flip_turn(rk), flip_nod(ry)))
            T['face'] = Grid((G.a + m.a) / 2, G.u, G.v).pack()
        if at['follow'] == 'head' and r in CLASS and r not in ('lensside',):
            dz = (rk[..., 0] * a).sum(1) / (a * a).sum()
            z, rk = z + dz, rk - np.stack([dz[:, None] * a[None], 0 * rk[..., 1]], -1)
            q = head_uv(oc, x, y)
            for f in ((1,), (1, -1))[side(n) == '']:
                Q = q * [f, 1]
                depth.setdefault(CLASS[r], []).append((Q, z / u, w1))
                imp = 3. if CLASS[r] in ('face', 'eye', 'mouth', 'nose', 'brow') else 1.
                fx.append(np.column_stack([Q, z / u]))
                fr.append((rk if f == 1 else rk[:, ::-1] * MR) / u)
                fy.append((ry if f == 1 else np.concatenate([ry[:, NK - 1::-1], ry[:, :NK - 1:-1]], 1) * MR) / u)
                fw.append(w1 * imp)
                fc.append(CLASS[r])
            if r in HAIR:
                k = strand(oc, n, np.stack([x, y], 1))
                ac = np.array([-k['v'][1], k['v'][0]])
                ac = ac if k['v'][1] < 0 or ac[0] > 0 else -ac         # across: to the viewer's right for a hanging strand
                ch = [0, 1, 2] + [len(R.sw) + j for j in range(4)]
                sway.setdefault(CLASS[r], []).append((k['q'], np.stack([S[:, ch] @ ac, S[:, ch] @ k['v']], -1) / k['n'], w1))
        elif r in BODY or at['follow'] in ('body', 'arm', 'neck'):
            c = BODY.get(r, 'torso')
            dz = (rk[..., 0] * ab).sum(1) / (ab * ab).sum()
            q = body_uv(oc, x, y)
            for f in ((1,), (1, -1))[side(n) == '']:
                body.setdefault(c, []).append((q * [f, 1], (z + dz) / oc.bu, w1))
                left = rk - np.stack([dz[:, None] * ab[None], 0 * rk[..., 1]], -1)
                tb.setdefault('arm' if at['follow'] == 'arm' else 'body', []).append((q * [f, 1], (left if f == 1 else left[:, ::-1] * MR) / oc.bu, w1))
                breath.append((q * [f, 1], S[:, 3] * (1, f)[0] * ([f, 1]) / oc.bu, w1))
            if at['follow'] == 'arm' or r == 'garment':
                arm.append((q, S[:, 4] / oc.bu, w1))
    J = lambda l, i: np.concatenate([v[i] for v in l])
    T['depth'] = {k: Field.fit(J(v, 0), J(v, 1), J(v, 2), deg=2, ridge=3e-3).pack() for k, v in depth.items()}
    T['body'] = {k: Field.fit(J(v, 0), J(v, 1), J(v, 2), deg=2, ridge=1e-2).pack() for k, v in body.items()}
    X, W = np.concatenate(fx), np.concatenate(fw)
    f1, f2 = Field.fit(X, np.concatenate(fr), W, deg=2, ridge=2e-3), Field.fit(X, np.concatenate(fy), W, deg=2, ridge=2e-3)
    T['turn'], T['nod'] = f1.pack(), f2.pack()
    # what a kind of hair does beside the common field
    T['own'], k = {}, 0
    e1, e2, by = np.concatenate(fr) - f1(X), np.concatenate(fy) - f2(X), {}
    for c, q, w in zip(fc, fx, fw):
        by.setdefault(c, []).append((q[:, :2], np.concatenate([e1[k:k + len(q)].reshape(len(q), -1), e2[k:k + len(q)].reshape(len(q), -1)], 1), w))
        k += len(q)
    for c, v in by.items():
        if c not in ('face', 'tie', 'ear', 'pin', 'glasses', 'tail'):
            T['own'][c] = Field.fit(J(v, 0), J(v, 1), J(v, 2), deg=2 if c in ('front', 'lock', 'crown', 'back') else 1, ridge=1e-2).pack()
    T['turnbody'] = {k: Field.fit(J(v, 0), J(v, 1), J(v, 2), deg=2, ridge=4e-3).pack() for k, v in tb.items()}
    T['breath'] = Field.fit(J(breath, 0), J(breath, 1), J(breath, 2), deg=2, ridge=1e-2).pack()
    T['arm'] = Field.fit(J(arm, 0), J(arm, 1), J(arm, 2), deg=2, ridge=3e-3).pack()
    # sway over the strand: straight and square share, nothing at the root
    T['sway'] = {}
    for k, v in sway.items():
        q, Y, w = J(v, 0), J(v, 1), J(v, 2)
        B = np.stack([q, q * q], 1) * w[:, None]
        T['sway'][k] = np.linalg.solve(B.T @ B + 2e-2 * np.eye(2) * (w ** 2).sum(), B.T @ (Y.reshape(len(Y), -1) * w[:, None])).reshape(2, 7, 2).round(5).tolist()
    # eyes: lids in the box of the white
    bx = paint_box(parts['White.l'])
    wh = bx[2:] - bx[:2]
    keys = EXKEYS['eye']
    for n, (sl, w, h) in sl_.items():
        r = oc[n]['role']
        x, y = rig_places(R, sl)
        if r in EYE:
            st = (np.stack([x, y], 1) - bx[:2]) / wh
            f = Field.fit(st, np_(R.Ex[sl][:, keys]) / wh, deg=2, ridge=1e-3)
            eyes[r] = f.pack()
            eyes[r]['rms'] = round(f.rms * float(wh[1]), 3)
            if r == 'iris':
                T['gaze'] = (np_(R.S[sl][:, 5:7]).mean(0) / wh).round(4).tolist()
        if r == 'brow':
            b = paint_box(parts[n])
            st = (np.stack([x, y], 1) - b[:2]) / (b[2:] - b[:2])
            T['brow'] = dict(Field.fit(st, np_(R.Ex[sl][:, EXKEYS['brow']]) / u, deg=1, ridge=1e-3).pack(), sway=(np_(R.S[sl][:, 7]).mean(0) / u).round(4).tolist())
    T['eye'] = eyes
    T['closed'] = _closed(parts, bx)
    # mouth: meshes and expression keys, in mouth widths from the mouth centre
    m = paint_box(parts['Mouth'])
    o, mw = np.array([(m[0] + m[2]) / 2, (m[1] + m[3]) / 2]), m[2] - m[0]
    def lip(n):
        sl, w, h = sl_[n]
        i = R.L.ix[n]
        v = np_(R.L.rest[int(R.L.vo[i]):int(R.L.vo[i + 1])] + R.d0[sl])[:, None]
        q = np.concatenate([v, v + np_(R.Ex[sl][:, EXKEYS['mouth']])], 1)
        return ((q - o) / mw).reshape(h, w, -1, 2).mean(0).transpose(1, 0, 2)          # shapes, points along the lip, 2
    if 'LipUp' in sl_ and 'LipLow' in sl_:
        from .mouth import even_lips
        T['lips'] = even_lips(lip('LipUp'), lip('LipLow'))
    print(f'template from {oc.name}: turn field leaves {f1.rms * 100:.1f}, nod field {f2.rms * 100:.1f} hundredths of a unit; lids leave (px)', {k: v['rms'] for k, v in eyes.items()})
    return T


def _closed(parts, bx, m=25):
    """middle line and thickness of the closed lash in the box of the white"""
    p = next((parts[n] for n in ('LashShut.l',) if n in parts), None)
    if p is None:
        return None
    a = np.asarray(p['img'])[..., 3].astype(float)
    a = a / 255 if a.max() > 1.5 else a
    r = p.get('res') or 4
    xs = np.nonzero(a.max(0) > .5)[0]
    o = []
    for x in np.linspace(xs[0], xs[-1], m).round().astype(int):
        q = np.nonzero(a[:, x] > .5)[0]
        o.append((p['ox'] + x / r, p['oy'] + np.median(q) / r, len(q) / r))
    o = np.array(o)
    wh = bx[2:] - bx[:2]
    return np.column_stack([(o[:, :2] - bx[:2]) / wh, o[:, 2] / wh[1]]).round(4).tolist()


# ---------------------------------------------------------------------------------------------------- use on a new character
def _halves(oc, n, x, band=.18):
    """share of the right-hand reading per vertex: parts of one side use one half, middle parts blend over the axis"""
    s = (x - oc.cx) / oc.unit
    if side(n):
        return np.full(len(x), float(side(n) == 'r'))
    return np.clip((s + band) / (2 * band), 0, 1)


def on_mesh(R, n, pts):
    """offsets of part n (all expression keys) at any places: read from its own mesh the way it is drawn, straight between vertices"""
    L, i = R.L, R.L.ix[n]
    w, h = L.vw[i], L.vh[i]
    a, b = int(L.vo[i]), int(L.vo[i + 1])
    g = (L.rest[a:b] + R.d0[R.src[a:b]] * torch.stack([R.sg[a:b], torch.ones_like(R.sg[a:b])], 1)).cpu().numpy()
    E = (R.Ex[R.src[a:b]] * torch.stack([R.sg[a:b], torch.ones_like(R.sg[a:b])], 1)[:, None]).cpu().numpy().reshape(h, w, -1)
    x, y = g[:w, 0], g[:, 1].reshape(h, w)                          # upright columns; rows may be curved
    i_ = np.clip(np.searchsorted(x, pts[:, 0], side='right') - 1, 0, w - 2)
    u = np.clip((pts[:, 0] - x[i_]) / (x[i_ + 1] - x[i_]), 0, 1)
    c = y[:, i_] * (1 - u) + y[:, i_ + 1] * u                       # heights of the rows at every point
    j_ = np.clip((c <= pts[:, 1][None]).sum(0) - 1, 0, h - 2)
    q_ = np.arange(len(pts))
    v = np.clip((pts[:, 1] - c[j_, q_]) / np.maximum(c[j_ + 1, q_] - c[j_, q_], 1e-6), 0, 1)[:, None]
    u = u[:, None]
    o = E[j_, i_] * (1 - u) * (1 - v) + E[j_, i_ + 1] * u * (1 - v) + E[j_ + 1, i_] * (1 - u) * v + E[j_ + 1, i_ + 1] * u * v
    return o.reshape(len(pts), NE, 2)


def lash_close(R, n, white, p):
    """what a lash has below the edge of the lid (outer corner line, spikes) shrinks toward the closing line instead of hanging below it"""
    S = R.slices()
    sl, w, h = S[n]
    x, y = rig_places(R, sl)
    a, w1, h1 = S[white]
    e = np.stack(rig_places(R, a), 1).reshape(h1, w1, 2)[0]                                  # upper edge of the white, a little inside the lash
    # the visible edge of the lid lies a little lower: where the paint of the lash ends, in the middle of the eye
    al, k_, low = np.asarray(p['img'])[..., 3], p.get('res') or 4, []
    al = al / 255 if al.max() > 1.5 else al
    for c in np.linspace(.3, .7, 15):
        cx, cy = e[0, 0] + c * (e[-1, 0] - e[0, 0]), np.interp(e[0, 0] + c * (e[-1, 0] - e[0, 0]), e[:, 0], e[:, 1])
        q = al[max(0, int((cy - p['oy']) * k_)):, int(np.clip((cx - p['ox']) * k_, 0, al.shape[1] - 1))]
        low.append(np.argmax(q < .5) / k_ if (q < .5).any() else len(q) / k_)
    ye = np.interp(x, e[:, 0], e[:, 1]) + float(np.median(low))
    at = on_mesh(R, n, np.stack([x, ye], 1))
    E = R.Ex[sl].cpu().numpy().astype(float)
    pos = ye[:, None] + at[..., 1]
    full = np.maximum(pos[:, 0] - ye, 1e-3)
    r = np.clip((pos[:, :1] - pos) / full[:, None], 0, 1.3)
    r[:, 6] = 0
    below = np.maximum(y - ye, 0)[:, None]
    m = (y > ye)
    k = EXKEYS['eye'][:8]
    E[np.ix_(m, k, [1])] = (pos + below * r - y[:, None])[np.ix_(m, k)][..., None]
    E[np.ix_(m, k, [0])] = at[..., 0][np.ix_(m, k)][..., None]
    R.Ex[sl] = torch.tensor(E, device=D, dtype=torch.float32)


def lash_keys(R, T, n, p, bx):
    """one lash for all lid positions: its edge row goes from the open lid to the closed line, what lies above keeps its thickness, what lies below
    (the line at the outer corner) shrinks to nothing. Two pictures that fade into each other would show the eye twice while it closes"""
    from .face import shut_line, eye
    s = side(n)
    close = (eye(R.oc, s) if R.oc.c.get('eyes') else {}).get('close') or {}
    sl, w, h = R.slices()[n]
    x, y = [q.reshape(h, w) for q in rig_places(R, sl)]
    r, ye, x = np.asarray(p['rows'], float), np.asarray(p['edge'], float), x[0]
    wh = bx[2:] - bx[:2]
    def field(role, px, py):
        st = np.stack([(px - bx[0]) / wh[0], (py - bx[1]) / wh[1]], 1)
        if s == 'r':
            st[:, 0] = 1 - st[:, 0]
        return Field.unpack(T['eye'][role])(st) * wh * (MR if s == 'r' else 1)
    F = field('lash', x, ye)                                        # points of the edge, keys, 2
    mid = (x > bx[0] + .25 * wh[0]) & (x < bx[2] - .25 * wh[0])
    a = np.asarray(p['img'])[..., 3] > .5
    thick = float((y[-1, mid] - y[0, mid]).mean() * a[:, int(.35 * a.shape[1]):int(.65 * a.shape[1])].mean())
    tip = np.array([x[0] if s == 'l' else x[-1], 0.])
    line, wing = shut_line(T, s, bx, thick, tip, {**close, 'down': 0})
    q = np.concatenate([line[:-3], np.asarray(wing[1:], float)])
    q = q[np.argsort(q[:, 0])]
    from scipy.interpolate import PchipInterpolator
    c = PchipInterpolator(q[:, 0], q[:, 1])(np.clip(x, q[0, 0], q[-1, 0]))      # middle of the closed line
    G = field('lashshut', x, c)[:, 6, 1]                             # what the smile makes of it
    c = c + thick / 2
    m = float((ye + F[:, 0, 1] - c)[mid].mean()) + float(close.get('down', 0))      # the height at which this lid closes anyway
    E = R.Ex[sl].cpu().numpy().astype(float).reshape(h, w, NE, 2)
    g = np.clip(F[mid][:, :6, 1].mean(0) / F[mid][:, 0, 1].mean(), 0, 1)
    for k in range(7):
        to, f = (c + m, g[k]) if k < 6 else (c + G, 1.)
        d = f * (to - ye)
        rr = np.where(r < 0, r * (1 - .10 * f), r * (1 - f))
        E[:, :, k, 1] = d[None] + (rr - r)[:, None]
        E[:, :, k, 0] = F[:, min(k, 6), 0][None]
    R.Ex[sl] = torch.tensor(E.reshape(w * h, NE, 2), device=D, dtype=torch.float32)


def lids(R, n, upper, lower):
    """eye white between the lids: its upper edge moves with the upper lash, its lower edge with the lower one, for every key.
    Lid shapes of its own would leave the iris (cut by the white) beside the lash as soon as the eye has another form than the
    measured one. The mesh of the white runs from lid to lid (face.eye_mesh), so rows are shares of the way between them"""
    sl, w, h = R.slices()[n]
    x, y = rig_places(R, sl)
    P = np.stack([x, y], 1).reshape(h, w, 2)
    u, l = on_mesh(R, upper, P[0]), on_mesh(R, lower, P[-1])
    gap = (P[-1, :, 1] - P[0, :, 1])[:, None] + l[..., 1] - u[..., 1]                         # opening that is left at every key
    shut = np.zeros(NE, bool)
    shut[[0, 6]] = True                                                                     # closed lid, closed smiling eye
    l[..., 1] -= np.where(shut[None], gap, np.minimum(gap, 0))
    t = np.linspace(0, 1, h)[:, None, None, None]
    E = (u[None] * (1 - t) + l[None] * t).reshape(w * h, NE, 2)
    R.Ex[sl] = torch.tensor(E, device=D, dtype=torch.float32)


def flip_turn(v):
    return v[:, ::-1] * MR


def flip_nod(v):
    return np.concatenate([v[:, NK - 1::-1], v[:, :NK - 1:-1]], 1) * MR


def shorter(r):
    """matrices that read turn keyforms (12 knots) and nod keyforms (2 x 5 turn knots) of the template at r times the slider"""
    f = lambda K, z: np.stack([np.interp(np.array(K) * r, z, np.eye(len(z))[i]) for i in range(len(z))])      # [old knot, new knot]
    A = np.delete(np.delete(f(KX, KX), 6, 0), 6, 1)                                       # the rest pose carries no keyform
    B = f([-30, -15, 0, 15, 30], [-30, -15, 0, 15, 30])
    Z = np.zeros_like(B)
    return A, np.block([[B, Z], [Z, B]])


def curve(k, r):
    """yaw per 5 degrees of the slider, for a character that reaches only r times the angle"""
    c = np.concatenate([[0], np.cumsum(k)])
    return np.diff(np.interp(np.arange(7) * 5 * r, np.arange(7) * 5, c))


def apply(R, T, parts, eyes=None, mouth=None, verbose=True):
    """first numbers of a new rig. eyes: {'l': [x0, y0, x1, y1], 'r': ...} boxes of the open eye whites (read from the paint when left
    out); mouth: [centre x, centre y, width]. Strand ends may be given per part: parts[n]['root'], parts[n]['tip'] (canonical px)."""
    oc, u, L = R.oc, R.oc.unit, R.L
    put = lambda k, sl, v: getattr(R, k).__setitem__(sl, torch.tensor(np.asarray(v), device=D, dtype=torch.float32))
    for k, v in T['glob'].items():
        v = torch.tensor(np.asarray(wide(v) if k == 'prof' else v), device=D, dtype=torch.float32) * (u if k in ('TH', 'TB') else 1)
        if tuple(v.shape) == tuple(getattr(R, k).shape):
            setattr(R, k, v)
    r1, r2 = oc.span
    R.yk[:], R.bk[:] = [torch.tensor(curve(q.cpu().numpy(), r), device=D, dtype=torch.float32) for q, r in ((R.yk, r1), (R.bk, r2))]
    if oc.yaw:
        R.yk[:] = torch.tensor(np.diff([0.] + oc.yaws), device=D, dtype=torch.float32)
    for i, r in ((0, r1), (2, r1 ** 2), (3, r1 ** 3), (10, r1), (11, r1), (1, r2), (4, r2 ** 2), (13, r2)):      # factors of the slider in the pose curves
        for q in (R.rh, R.rb, R.TH, R.TB):
            q[i] *= r
    Kt, Kn = shorter(r1)
    Kb = shorter(r2)[0]
    R.rh[16], R.rb[16], R.TH[16], R.TB[16], R.pit[2] = 0, 0, 0, 0, 0          # the framing of the measured clips; the neutral pose is the picture
    R.rh[7] = float(oc.c.get('tilt', 14.)) / 3                      # degrees the head leans at AngleZ 30; the measured character hardly did
    F = {k: Field.unpack(v) for k, v in T['depth'].items()}
    B = {k: Field.unpack(v) for k, v in T['body'].items()}
    own = {k: Field.unpack(v) for k, v in T['own'].items()}
    tbody = {k: Field.unpack(v) for k, v in T['turnbody'].items()}
    turn, nod, breath, arm = [Field.unpack(T[k]) for k in ('turn', 'nod', 'breath', 'arm')]
    eyes = eyes or {s: paint_box(parts['White.' + s]) for s in 'lr' if 'White.' + s in parts}
    hair = {}
    if oc.c.get('sway', 'bend') == 'bend':                          # "sway": "clips" takes the swing measured on the template character
        hair = set_hair(R, parts)
    for n, (sl, w, h) in R.slices().items():
        at, r, p = oc[n], oc[n]['role'], parts[n]
        x, y = rig_places(R, sl)
        rh = _halves(oc, n, x)[:, None]
        S = np.zeros((len(x), R.ns, 2))
        own_z = p.get('z') is not None
        if at['follow'] == 'head':
            q = head_uv(oc, x, y)
            q = q * [np.where(rh[:, 0] > .5, -1, 1)[0], 1] if side(n) else np.stack([-np.abs(q[:, 0]), q[:, 1]], 1)
            z = np.asarray(L.z0[n], float) / u if own_z else F[CLASS[r]](q) if r in CLASS and CLASS[r] in F else oc.depth(n, x, y) / u
            if r == 'mark':
                z = z + .01
            top = 0.                                                # roots near the crown lie on the scalp and move with it: they stay below the crown in every pose
            if r in ROOTED and 'crown' in F:
                k = strand(oc, n, np.stack([x, y], 1), p.get('root'), p.get('tip'))
                if (k['root'][1] - oc.marks['eye']) / u < -1.1:
                    top = 1 - np.clip(k['q'] / .4, 0, 1)
                    top = top * top * (3 - 2 * top)
                    z = z - top * np.maximum(z - F['crown'](q) - .05, 0) * (not own_z)
            put('z', sl, z * u)
            q3 = np.column_stack([q, z])
            f, g = turn(q3), nod(q3)
            if CLASS.get(r) in own:
                e = own[CLASS[r]](q)
                if np.ndim(top) and 'crown' in own:
                    e = e + top[:, None] * (own['crown'](q) - e)
                f, g = f + e[:, :24].reshape(f.shape), g + e[:, 24:].reshape(g.shape)
            f, g = np.einsum('nkc,kj->njc', f, Kt), np.einsum('nkc,kj->njc', g, Kn)
            put('Rk', sl, ((1 - rh[..., None]) * f + rh[..., None] * flip_turn(f)) * u)
            put('Ry', sl, ((1 - rh[..., None]) * g + rh[..., None] * flip_nod(g)) * u)
            if r == 'face':                                                               # both halves are in the grid
                e = Grid.unpack(T['face'])(head_uv(oc, x, y)) * u
                put('z', sl, e[:, 0]), put('Rk', sl, np.einsum('nkc,kj->njc', e[:, 1:25].reshape(-1, 12, 2), Kt)), put('Ry', sl, np.einsum('nkc,kj->njc', e[:, 25:].reshape(-1, 2 * NK, 2), Kn))
            if n in hair:
                S[:] = hair[n]
            elif r in HAIR:
                k = strand(oc, n, np.stack([x, y], 1), p.get('root'), p.get('tip'))
                c = np.array(T['sway'].get(CLASS[r]) or T['sway']['hang'])
                v = np.tensordot(np.stack([k['q'], k['q'] ** 2], 1), c, 1)             # points, channel, (across, along)
                ac = np.array([-k['v'][1], k['v'][0]])
                ac = ac if k['v'][1] < 0 or ac[0] > 0 else -ac
                d = (v[..., :1] * ac + v[..., 1:] * k['v']) * k['n'] * float(p.get('soft', 1.))
                for j, ch in enumerate([0, 1, 2] + [len(R.sw) + q_ for q_ in range(4)]):
                    S[:, ch] = d[:, j]
        else:
            c, w = BODY.get(r, 'torso'), oc.bu
            q = body_uv(oc, x, y)
            q = np.stack([-np.abs(q[:, 0]), q[:, 1]], 1)
            if not own_z:
                put('z', sl, B[c](q) * w if c in B and r not in ('animaltail', 'bodyback') else oc.depth(n, x, y))
            f = np.einsum('nkc,kj->njc', tbody['arm' if at['follow'] == 'arm' else 'body'](q), Kb)
            put('Rk', sl, ((1 - rh[..., None]) * f + rh[..., None] * flip_turn(f)) * w)
            m = np.where(rh > .5, -1., 1.) if side(n) else np.sign(-(x - oc.cx))[:, None]
            S[:, 3] = breath(q) * np.concatenate([m, np.ones_like(m)], 1) * w * float(p.get('breath', 1.))
            if at['follow'] == 'arm' or 'Arm' in at['sway']:
                v = arm(q) * w
                S[:, 4] = np.where(rh > .5, v * [1, -1], v)
        # eyes, brows
        s_ = side(n)
        if r in EYE and s_ in eyes and r in T['eye']:
            bx = np.asarray(eyes[s_], float)
            wh = bx[2:] - bx[:2]
            st = (np.stack([x, y], 1) - bx[:2]) / wh
            if s_ == 'r':
                st[:, 0] = 1 - st[:, 0]
            e = Field.unpack(T['eye'][r])(st) * wh
            E = np.zeros((len(x), NE, 2))
            E[:, EXKEYS['eye']] = e * (MR if s_ == 'r' else 1)
            put('Ex', sl, E)
            if r == 'iris':
                g = np.array(T['gaze']) * wh
                S[:, 5], S[:, 6] = g[0] * ([1, -1] if s_ == 'r' else [1, 1]), g[1] * (MR if s_ == 'r' else 1)
        if r == 'brow':
            b = paint_box(p)
            st = (np.stack([x, y], 1) - b[:2]) / (b[2:] - b[:2])
            if s_ == 'r':
                st[:, 0] = 1 - st[:, 0]
            E = np.zeros((len(x), NE, 2))
            E[:, EXKEYS['brow']] = Field.unpack(T['brow'])(st) * u * (MR if s_ == 'r' else 1)
            put('Ex', sl, E)
            S[:, 7] = np.array(T['brow']['sway']) * u * (MR if s_ == 'r' else 1)
        if p.get('ex') is not None and len(p['ex']) == len(x):      # drawn mouth: mouth.py worked out every shape
            E = np.zeros((len(x), NE, 2))
            E[:, EXKEYS['mouth']] = np.asarray(p['ex'], float)
            put('Ex', sl, E)
        # channels of this character only: ears turn about their base, a tail swings with the square of the way to its tip
        for q_ in at['sway']:
            if q_ in ('Tail', 'TailTip') and q_ in R.sw and (at.get('cut') or {}).get('middle'):
                # a rod along its middle line: every piece turns, none gets longer. "bend": degrees of the whole and of the outer half at one unit
                from .sway import rod
                from .cut import smooth_curve
                if q_ == 'Tail':
                    g_ = oc.c.get('tail', {}).get('bend', [20., 26.])
                    for c_, v_ in rod(smooth_curve(at['cut']['middle'], False, 4.), places(R, parts, n, sl), *g_).items():
                        S[:, R.sw.index(c_)] = v_
                continue
            if q_ in ('Ear', 'Tail') and q_ in R.sw:
                pts = places(R, parts, n, sl)
                if q_ == 'Ear':
                    e_ = [p.get('root'), p.get('tip')]
                    if p.get('there') is not None and e_[0] is not None:      # cut from a side picture: root and tip were read there, the ear turns in the neutral picture
                        w_ = [1 / (np.sum((np.asarray(p['there'], float) - np.asarray(q, float)[:2]) ** 2, 1) + 1.) ** 2 for q in e_]
                        e_ = [(w[:, None] * pts).sum(0) / w.sum() for w in w_]
                    k = strand(oc, n, pts, *e_)
                    # the foot of an ear is grown on: it stays under the hair, only the free part bends
                    q = np.clip(k['q'] / .8, 0, 1)
                    a_, d_ = math.radians(float(oc.c.get('ear', {}).get('bend', 9.))) * q * q * (3 - 2 * q), pts - k['root']
                    d = np.stack([d_[:, 0] * (np.cos(a_) - 1) - d_[:, 1] * np.sin(a_), d_[:, 0] * np.sin(a_) + d_[:, 1] * (np.cos(a_) - 1)], 1)
                else:
                    top = pts[np.argmin(pts[:, 1])]
                    k = strand(oc, n, pts, p.get('root', top), p.get('tip'))
                    a_ = math.radians(16.) * k['q'] ** 1.3
                    d_ = pts - k['root']
                    d = np.stack([d_[:, 0] * (np.cos(a_) - 1) - d_[:, 1] * np.sin(a_), d_[:, 0] * np.sin(a_) + d_[:, 1] * (np.cos(a_) - 1)], 1)
                S[:, R.sw.index(q_)] = d
        put('S', sl, S)
    own_ = R.slices()
    for n in own_:
        s_ = side(n)
        a_, b_ = [next((q for q in oc.by_role(r) if side(q) == s_ and q in L.ix), None) for r in ('lash', 'lashlow')]
        if oc[n]['role'] == 'white' and a_ and b_ and parts[n].get('lids'):
            if a_ in own_ and parts[a_].get('edge') is not None:
                lash_keys(R, T, a_, parts[a_], np.asarray(eyes[s_], float))
            elif a_ in own_:
                lash_close(R, a_, n, parts[a_])
            lids(R, n, a_, b_)
    if R.stiff:
        stiff(R)
    if verbose:
        print(f'template of {T["source"]} applied to {len(R.slices())} parts of {oc.name}')


NOD = dict(pitch=.85, shift=(-1.5, 2.4), pivot=.45)                 # degrees per slider degree; y shift of the head in px at unit 95 by Y/10 and its square; height of the nod axis below the eyes in units


DRAG = dict(x=.5, y=.22, lean=5.)                                    # what the head drags along: units the neck and the shoulders shift sideways at BodyX 1, up and down at BodyY 1; degrees of lean at BodyZ 1


def pole(R, n, sl):
    """a part that keeps its shape: the turn of the body only shifts it"""
    from .rig import KX
    R.z[sl] = 0.
    u = R.L.rest[R.fv][sl][:, 0] - R.cx
    w = (R.pw @ R.prof)[R.fv][sl][:, 0]
    b = R.yaw(torch.tensor([k for k in KX if k], device=D, dtype=torch.float32), R.bk)
    R.Rk[sl] = 0.
    R.Rk[sl, :, 0] = u[:, None] * (1 - torch.cos(b[None] * w[:, None]))
    if R.oc[n]['role'] == 'neckshade':                              # the shade of the jaw: at a turn the jaw rises from the chin to the ear, and its shade with it
        a, c = R.oc.c.get('neckshade', [14 * R.oc.unit / 95, -6 * R.oc.unit / 95])      # px down at the front of the neck and up at its back, and of the whole at slider 30
        k = torch.tensor([q / 30 for q in KX if q], device=D, dtype=torch.float32)
        R.Rk[sl, :, 1] = (c * k.abs())[None] + a * (u / u.abs().max().clamp(min=1.))[:, None] * k[None]


def m_hip(oc):
    return float(oc.marks['hip'])


def stand(R):
    """legs between hips and floor: where the hips go is read from the belt of the finished body"""
    from .legs import Legs
    from .rig import rest_pose
    oc, L = R.oc, R.L
    if not oc.stand:
        return
    s, on = Legs(R), [n for n in L.ix if n in oc.hips() and oc[n]['role'] not in ('skirt', 'animaltail')][:1]
    if not s.leg or not on:
        return
    i = slice(int(L.vo[L.ix[on[0]]]), int(L.vo[L.ix[on[0]] + 1]))
    at = lambda **v: R(rest_pose(1, **v))[0, i].cpu().numpy().astype(float)
    p0, o = at(), {}
    for c in ('BodyZ', 'BodyY', 'Breath'):
        d = at(**{c: 1.}) - p0                                      # a turn and a shift
        q = p0 - p0.mean(0)
        w = (q[:, 0] * d[:, 1] - q[:, 1] * d[:, 0]).sum() / (q ** 2).sum()
        o[c] = lambda v, w=w, m=p0.mean(0), t=d.mean(0): v + t + w * np.stack([-(v - m)[:, 1], (v - m)[:, 0]], 1)
    s.rest(o.get)
    if not oc.c.get('turns'):                                       # with side pictures views.lower does this
        steps(R, s, i)


def steps(R, s, i):
    """turn of the legs for a character without side pictures: the hips go where the belt (vertices i) goes at a full turn, the feet follow"""
    from .rig import KX, rest_pose
    L, u = R.L, R.oc.unit
    rest = L.rest[i].cpu().numpy().astype(float)
    x = (rest[:, 0] - R.cx) / u
    A = np.stack([np.ones_like(x), x, x ** 2, x ** 3], 1)
    lo, hi = x.min(), x.max()
    a = np.sin(np.abs(R.yaw(torch.tensor([q for q in KX if q], device=D, dtype=torch.float32), R.bk).cpu().numpy()))
    ks, v = [q for q in KX if q], L.rest.cpu().numpy().astype(float)
    sl = R.slices()
    for g in (-1., 1.):
        d = R(rest_pose(1, AngleX=30. * g, BodyX=g))[0, i].cpu().numpy().astype(float) - rest
        c = np.linalg.solve(A.T @ A + 1e-3 * np.eye(4), A.T @ d)
        way = lambda q: np.stack([np.ones_like(q), q, q ** 2, q ** 3], -1) @ c
        e, m = way(np.array([lo, hi])), .5 * (lo + hi)
        ends = lambda p: p + e.mean(0) + ((p[:, 0] - R.cx) / u - m)[:, None] * (e[1] - e[0]) / (hi - lo)
        P = v.copy()
        s.turned(P, ends, float(e[:, 0].mean()), float((e[1, 0] - e[0, 0]) / ((hi - lo) * u)), g)
        for n in s.on:
            if n in sl:
                q = sl[n][0]
                w = torch.tensor(P[R.fv[q].cpu().numpy()] - v[R.fv[q].cpu().numpy()], device=D, dtype=torch.float32)
                for j, k in enumerate(ks):
                    if k * g > 0:
                        R.Rk[q, j] = w * float(a[j] / a.max())


def stiff(R):
    """a head that stays one solid piece: it turns and nods by the depth of its parts alone and sits on the neck joint, which the body carries.
    Clip numbers of another character are kept only for hair, eyes and mouth; on face, neck and clothes they look like jelly"""
    from .rig import NF17
    oc, u = R.oc, R.oc.unit
    o = {**NOD, **oc.c.get('nod', {})}
    for n, (sl, w, h) in R.slices().items():
        if oc[n]['follow'] == 'head':
            R.Rk[sl] = 0
        R.Ry[sl] = 0
        if oc[n]['pole']:
            pole(R, n, sl)
    R.pit[:] = torch.tensor([o['pitch'], o['pitch'], 0.], device=D)
    d = {**DRAG, **oc.c.get('drag', {})}
    keep = R.TB[[NF17.index(k) for k in ('BZ', 'Breath')]].clone()
    lean = d['lean'] * .3 / max(float(R.rb[NF17.index('BZ')]), 1e-3)
    R.TB[:], R.rb[:] = 0, 0
    R.TB[NF17.index('BX'), 0], R.by = d['x'] * oc.bu, float(d['y'] * oc.bu)
    R.TB[NF17.index('BZ')], R.TB[NF17.index('Breath'), 1] = keep[0] * lean, keep[1, 1]
    R.rb[NF17.index('BZ')] = d['lean'] * .3
    # sideways and up or down: how much of the drag arrives at a height. The legs have their own rule (legs.py)
    m, hip = oc.marks, m_hip(oc)
    put = lambda i, x, y: R.prof.__setitem__((slice(None), i), torch.tensor(np.interp(oc.heights, x, y), device=D, dtype=torch.float32))
    put(2, [m['shoulder'], m['waist'], hip - 1, hip, m['foot']], [1., .75, .7, .4, 0.])
    put(3, [m['shoulder'], m['waist'], hip, m['knee']], [1., .45, .2, 0.])
    low = torch.tensor([y >= hip for y in oc.heights], device=D)
    R.prof[low, 0], R.prof[low, 1] = 0., 0.
    for n, (sl, w, h) in R.slices().items():
        if oc[n]['block']:
            R.S[sl, 3] = 0                                          # what hangs below the belt does not breathe
    slats(R)
    stand(R)
    seat(R, [n for n in oc.by_role('choker', 'neck') if n in R.L.ix][:1], o)      # the part that carries the anchor of the side pictures too (views.shifts)


def seat(R, on, o):
    """pose curves of the head: it goes where the body carries the neck (body turn, lean, breath, arms), leans with it, and turns about the joint"""
    from .rig import rest_pose, NF17
    q = np.array([(x, z, b, a) for x in np.linspace(-1, 1, 9) for z in (-1, -.5, 0, .5, 1) for b, a in ((0, 0), (1, 0), (0, 1))])
    t = rest_pose(len(q), BodyX=torch.tensor(q[:, 0]), BodyZ=torch.tensor(q[:, 1]), Breath=torch.tensor(q[:, 2]), Arm=torch.tensor(q[:, 3]))
    R.TH[:] = 0
    tilt = float(R.rh[7])
    R.rh[:] = 0
    R.rh[7], R.rh[8] = tilt, R.rb[8]
    if on:
        i = R.L.ix[on[0]]
        s = slice(int(R.L.vo[i]), int(R.L.vo[i + 1]))
        y = R.L.rest[s, 1]
        low = y > y.max() - .25 * R.oc.unit                                 # its lower end
        h = R.head.clone()
        R.head[s] = 0                                               # as the body alone carries it
        P = R(t)[:, s][:, low].mean(1)
        c = R(rest_pose(1))[:, s][:, low].mean(1)[0]
        R.head.copy_(h)
        F_ = R.feat(t)
        use = [NF17.index(k) for k in ('BX', 'BX2', 'BZ', 'BXBZ', 'Breath', 'Arm')]
        e = P - c
        # the head rolls about its own point at the height of the neck mark: what the roll of the body does between there and the choker is no shift
        d = float(y[low].mean()) - R.ny
        e[:, 0] += torch.sin((F_ @ R.rh) * math.pi / 180) * d
        A = F_[:, use]
        R.TH[use] = torch.linalg.solve(A.T @ A + 1e-4 * torch.eye(len(use), device=D), A.T @ e)
        R.seat_left = float((A @ R.TH[use] - e).norm(dim=1).max())
    k = R.oc.unit / 95
    R.TH[NF17.index('Y'), 1], R.TH[NF17.index('Y2'), 1] = o['shift'][0] * k, o['shift'][1] * k
    # nod about an axis below the eyes: seen from the side the chin goes back when the forehead comes forward
    a = float(R.yaw(torch.tensor([30.], device=D), R.yk)[0])
    R.TH[NF17.index('XY'), 0] = -o['pivot'] * R.oc.unit * math.sin(math.radians(o['pitch'] * 10)) * math.sin(a)


def load(path=None):
    import os
    from .config import ASSETS
    return json.load(open(path or os.path.join(ASSETS, 'motion', 'template.json'), encoding='utf8'))
