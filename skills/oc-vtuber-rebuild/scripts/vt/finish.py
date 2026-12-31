"""Finished locks of hair (art/locks, see intake.py) and the paint of the picture become one part: what the picture shows stays as drawn, everything
that it hides, and the edges between two locks, come from the finished lock. Its outline is drawn to the visible outline first, softly, so that
small frays of the cut do not come along; its colours take over the tone of the picture around them."""
import json, os
import numpy as np
import cv2
from .picture import imread

_note = {}


def finished(oc, n, off, shape, k):
    """finished lock in the frame that begins at `off` (canonical px) with `shape` texels, or None"""
    f = oc.at('art/locks/places.json')
    if not os.path.exists(f):
        return None
    key = (f, os.path.getmtime(f))
    if key not in _note:
        _note.clear()
        _note[key] = json.load(open(f, encoding='utf8'))
    q, g = _note[key].get(n), oc.at(f'art/locks/{n}.png')
    if q is None or not os.path.exists(g):
        return None
    a = imread(g)
    if q['res'] != k:
        p = np.dstack([a[..., :3] * a[..., 3:], a[..., 3:]])
        p = cv2.resize(p, None, fx=k / q['res'], fy=k / q['res'], interpolation=cv2.INTER_AREA if k < q['res'] else cv2.INTER_CUBIC).clip(0, 1)
        a = np.dstack([p[..., :3] / np.maximum(p[..., 3:], 1e-3), p[..., 3]])
    X, Y = int(round((q['ox'] - off[0]) * k)), int(round((q['oy'] - off[1]) * k))
    o = np.zeros((*shape, 4), np.float32)
    ys, xs, ye, xe = max(0, Y), max(0, X), min(shape[0], Y + a.shape[0]), min(shape[1], X + a.shape[1])
    if ye <= ys or xe <= xs:
        return None
    o[ys:ye, xs:xe] = a[ys - Y:ye - Y, xs - X:xe - X]
    return bleed(o)


def carried(oc, c, off, shape, k, seen, cover, grow):
    """the complete lock of the neutral picture as it lies in the side picture of its twin, bent onto the outline that is seen there. So the twin
    has the same hidden root and the same hidden edges, and nothing comes out from below its neighbours between the pictures"""
    from . import parts as store
    from .views import way
    W = way(oc, c['view'], c['twin'])
    p = store.load(oc, [c['twin']]).get(c['twin']) if os.path.exists(oc.data('parts.json')) else None
    if W is None or p is None:
        return None
    s = 2.                                                          # px between the points where the way back is worked out
    h, w = shape
    x, y = np.arange(0, w / k + s, s), np.arange(0, h / k + s, s)
    g = np.stack(np.meshgrid(x, y), -1)
    q = W.back(g.reshape(-1, 2) + off).reshape(*g.shape[:2], 2)
    X, Y = np.meshgrid((np.arange(w) + .5) / k / s, (np.arange(h) + .5) / k / s)
    q = cv2.remap(q.astype(np.float32), X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR)
    a, r = p['img'].astype(np.float32), p['res']
    a = np.dstack([a[..., :3] * a[..., 3:], a[..., 3:]])
    a = cv2.remap(a, ((q[..., 0] - p['ox']) * r - .5).astype(np.float32), ((q[..., 1] - p['oy']) * r - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    F = bleed(np.dstack([a[..., :3] / np.maximum(a[..., 3:], 1e-3), a[..., 3]]))
    if not (F[..., 3] > .5).any():
        return None
    own = seen & ~grow(cover, 2.5 * k)
    return snap(F, seen, grow(own, 1.5 * k) & ~grow(cover, 1.5 * k), k, reach=6.)


def bleed(a, least=.5):
    """colour of the edge texels from inside: nothing of a white or dark background is left in them"""
    m = a[..., 3] > .97
    if not m.any():
        m = a[..., 3] > least
    if not m.any():
        return a
    _, l = cv2.distanceTransformWithLabels((~m).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    c = np.zeros((l.max() + 1, 3), np.float32)
    c[l[m]] = a[m][:, :3]
    return np.dstack([np.where(m[..., None], a[..., :3], c[l]), a[..., 3]])


def signed(m):
    """distance from the outline, positive inside (texels)"""
    q = m.astype(np.uint8)
    return cv2.distanceTransform(q, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - q, cv2.DIST_L2, 5)


def soft(v, m, sizes, rest=None):
    """values known on the mask m spread over the picture: narrow average where there is enough, wider ones elsewhere, `rest` far away"""
    v, m = v.astype(np.float32), m.astype(np.float32)
    h, w_ = m.shape
    f = max(1, int(min(sizes) / 2.5))                               # so soft that a fraction of the texels is enough
    q = lambda z: cv2.resize(z, (max(1, w_ // f), max(1, h // f)), interpolation=cv2.INTER_AREA) if f > 1 else z
    v, m = q(v * m[..., None]), q(m)
    v = v.reshape(*m.shape, -1)
    o = np.zeros_like(v) + (0 if rest is None else np.asarray(rest, np.float32))
    for s in sorted(sizes, reverse=True):
        w = cv2.GaussianBlur(m, (0, 0), s / f)
        a = cv2.GaussianBlur(v, (0, 0), s / f).reshape(v.shape) / np.maximum(w, 1e-6)[..., None]
        t = np.clip(w / .04, 0, 1)[..., None]
        o = o * (1 - t) + a * t
    return cv2.resize(o, (w_, h), interpolation=cv2.INTER_LINEAR) if f > 1 else o


def snap(F, M, own, k, reach=3.5, width=7., rounds=3):
    """the finished lock bent softly so that its outline lies on the visible outline of the cut one. M: mask of the cut lock, own: texels near
    which the outline of M is really seen"""
    h, w = M.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    D, sd = np.zeros((h, w, 2), np.float32), signed(M)
    rim = (np.abs(sd) < 1.2) & own
    if rim.sum() < 20 * k:
        return F
    pre = np.dstack([F[..., :3] * F[..., 3:], F[..., 3:]])
    G = F
    for _ in range(rounds):
        s = cv2.GaussianBlur(signed(G[..., 3] > .5), (0, 0), 1.5 * k)
        s0 = signed(G[..., 3] > .5)
        gx, gy = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3) / 8
        l = np.maximum(np.hypot(gx, gy), .3)
        e = s0 - sd                                                 # > 0: the finished outline lies outside the seen one there
        z = rim & (np.abs(e) < reach * k)
        if z.sum() < 20 * k:
            return F
        v = np.dstack([-e * gx / l / l.clip(1), -e * gy / l / l.clip(1)])
        D = D + soft(v, z, (width * k, 3 * width * k), 0 * v[0, 0])
        q = cv2.remap(pre, x + D[..., 0], y + D[..., 1], cv2.INTER_LINEAR)
        G = np.dstack([q[..., :3] / np.maximum(q[..., 3:], 1e-3), q[..., 3]])
    return bleed(G)


def foreign(c, inside, where, ink):
    """0..1 for texels of `where`: colour that is no mixture of the line colour and the colours of the lock itself (skin, white, another hair colour
    in the outermost texels of a cut). Works for every hair colour that differs from its neighbour"""
    o = np.zeros(where.shape, np.float32)
    p = c[inside]
    if len(p) < 200 or not where.any():
        return o
    lab = lambda q: cv2.cvtColor(np.asarray(q, np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB)[:, 0]
    p = lab(p[::max(1, len(p) // 4000)])
    cv2.setRNGSeed(1)
    P = cv2.kmeans(p, 8, None, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, .5), 1, cv2.KMEANS_PP_CENTERS)[2]
    I, q = lab(ink)[0], lab(c[where])
    v = P - I
    t = np.clip((q - I) @ v.T / np.maximum((v * v).sum(1), 1), 0, 1.1)
    d = np.linalg.norm((q - I)[:, None] - t[..., None] * v[None], axis=2).min(1)
    o[where] = np.clip((d - 9) / 8, 0, 1)
    return o


def blend(oc, n, F, out, a, seen, hid, cover, al, k, grow, least=.78, warn=print, keep=False):
    """F: finished lock, out/a: colours and alpha of the cut lock, seen/hid: its visible and its predicted texels, cover: parts in front,
    al: alpha of the picture, keep: what the picture shows stays as it is, the finished lock only completes the covered rest
    -> colours, alpha, predicted texels"""
    M, S = seen | hid, seen.shape
    y, x = np.nonzero(M | (F[..., 3] > .02))                        # only the area of the lock
    b = slice(max(0, y.min() - 3 * k), y.max() + 3 * k), slice(max(0, x.min() - 3 * k), x.max() + 3 * k)
    whole = out, a, hid
    F, out, a, seen, hid, cover, al, M = [q[b] for q in (F, out, a, seen, hid, cover, al, M)]
    fit = ((F[..., 3] > .5) & M).sum() / max(((F[..., 3] > .5) | M).sum(), 1)
    if fit < least:
        warn(f'{n}: the finished lock in art/locks does not fit its shape any more ({fit:.2f}), not used: ask for a new one')
        return whole
    own = seen & ~grow(hid | cover, 2.5 * k)
    own = grow(own, 1.5 * k) & ~grow(hid | cover, 1.5 * k)
    F = snap(F, M, own, k)
    f, af = F[..., :3], F[..., 3]
    step = lambda d, lo, hi: np.clip((d / k - lo) / (hi - lo), 0, 1)
    d1 = cv2.distanceTransform((~(hid | cover)).astype(np.uint8), cv2.DIST_L2, 5)
    d2 = cv2.distanceTransform(np.pad(M & (af > .5), 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    from .cut import color
    away = foreign(out, seen & (d2 > 3 * k) & (d1 > 3 * k), seen & (d2 < 3.2 * k), color('ink', oc))
    away = cv2.GaussianBlur(away, (0, 0), .3 * k)                   # colours of a neighbour in the outermost texels
    w = np.minimum(step(d1, .8, 3.), np.maximum(step(d2, 1., 2.8), 1 - np.clip(away * 1.6, 0, 1))) * seen
    if keep:
        w = np.where(af < .9, 1., w) * seen
    w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), .25 * k) * seen
    m = (w > .8) & (af > .95) & (d2 > 1.5 * k)
    if m.sum() < 60:
        m = seen & (af > .95)
    if m.any():
        d = out - f
        f = f + soft(np.where(m[..., None], d, 0), m, (3.5 * k, 9 * k), np.median(d[m], 0)).clip(-.3, .3)
    c = out * w[..., None] + f.clip(0, 1) * (1 - w[..., None])
    s = cv2.GaussianBlur((grow(M, .9 * k) | grow(cover, -.6 * k)).astype(np.float32), (0, 0), .35 * k)       # free below other parts, else on the seen outline
    af = np.minimum(af, np.clip(s * 2 - .5, 0, 1))
    if keep:
        af = np.where(seen, np.maximum(af, a), af)
    o, p, q = whole[0].copy(), np.zeros(S, np.float32), np.zeros(S, bool)
    o[b], p[b], q[b] = c, af, (af > .5) & ~seen
    return o, p, q
