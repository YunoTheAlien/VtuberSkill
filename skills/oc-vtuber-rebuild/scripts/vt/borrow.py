"""Paint of a part from another drawn view. What legs or arms hide in the neutral picture is often drawn completely in a side or back view (a tail in the
view from behind). Drawn fur is better than any invented fill, and one source for the whole part leaves no seam.

"cut": {..., "borrow": {"view": "back", "flip": true, "own": ["#8a2cc0", ...], "other": ["#43304a", ...], "area": [[x, y], ...], "pairs": [[x, y, X, Y], ...],
"drop": ["#6aeefc"], "ink": 1.5}}
  own, other  colours of the part and of what lies around it: a pixel belongs to the nearest one; the largest piece inside `area` is the part
  pairs       the same points in that view (x, y) and in the neutral picture (X, Y): corners of marks, tips of tufts, bends of the outline
  drop        colours that are layers of their own and are painted over (stripes)
  flip        the view is kept mirrored in "source", the numbers here are those of the picture as it was drawn
The neutral cut gives the light: soft shading is taken over from what is visible there and goes on into the hidden area."""
import cv2
import numpy as np
from .cut import grow, islands, push_pull


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255


def lab(a):
    return cv2.cvtColor(np.asarray(a, np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(np.shape(a))


def low(a, m, r):
    """soft average of paint a over mask m, known also outside of it"""
    m = m.astype(np.float32)
    w = cv2.GaussianBlur(m, (0, 0), r)
    q = cv2.GaussianBlur(a * m[..., None], (0, 0), r) / np.maximum(w, 1e-3)[..., None]
    return push_pull(q.astype(np.float32), w > .15)


def borrow(oc, n, p, o):
    from .cut import source
    from .views import Warp
    k = oc.texels
    a = source(oc, o['view'])
    if o.get('flip'):
        a = a[:, ::-1]
    P = np.array([[*q, .002][:5] for q in o['pairs']], float)          # x, y, X, Y, how loosely it holds
    A = np.asarray(o['area'], float)
    x0, y0 = np.floor(A.min(0)).astype(int)
    x1, y1 = np.ceil(A.max(0)).astype(int)
    b = np.ascontiguousarray(a[y0 * k:y1 * k, x0 * k:x1 * k, :3] * a[y0 * k:y1 * k, x0 * k:x1 * k, 3:] + 1 - a[y0 * k:y1 * k, x0 * k:x1 * k, 3:]).astype(np.float32)
    own, other = lab(np.stack([rgb(c) for c in o['own'] + o.get('drop', [])])), lab(np.stack([rgb(c) for c in o['other']]))
    L = lab(b)
    dist = lambda C: np.min([((L - c) ** 2).sum(-1) for c in C], 0)
    m = dist(own) < dist(other)
    z = np.zeros(m.shape, np.uint8)
    cv2.fillPoly(z, [np.round((A - [x0, y0]) * k).astype(np.int32)], 1)
    m &= z > 0
    d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, d)      # thin lines inside
    c, q, st, _ = cv2.connectedComponentsWithStats(m)
    m = q == 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
    m = islands(1. - m.astype(np.float32), 0, 30 * k * k) < .5         # holes, but not where the background shines through
    m &= ~((L[..., 0] > 88) & (dist(own) > 400) & ~(dist(lab(rgb(o['drop'][0])[None])) < 900 if o.get('drop') else False))
    q = cv2.GaussianBlur(np.pad(m, 4 * k).astype(np.float32), (0, 0), .75 * k)[4 * k:-4 * k, 4 * k:-4 * k]      # a clean curve; thin tips stay
    m = (q > .5) | (m & (cv2.distanceTransform((q > .5).astype(np.uint8), cv2.DIST_L2, 5) > 0)) | (m & (cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_TOPHAT, d) > 0) & (q > .3))
    drop = np.zeros(m.shape, bool)
    if o.get('drop'):
        dc, rest = lab(np.stack([rgb(c) for c in o['drop']])), lab(np.stack([rgb(c) for c in o['own'] + o['other']]))
        drop = grow(dist(dc) < dist(rest), 1.8 * k) & m
    paint = push_pull(b, m & ~drop & (cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) > 1.2 * k))
    keep = m & ~drop
    b = np.where(keep[..., None], b, paint)
    edge = m & ~grow(m, -1.6 * k)                                     # its old outline goes, the new one has the same width everywhere
    b = np.where((edge & (lab(b)[..., 0] < lab(paint)[..., 0] - 6))[..., None], paint, b)
    # onto the neutral picture
    w = Warp(np.column_stack([P[:, 2:4], P[:, :2], P[:, 4]]), oc.unit)
    f = Warp(P, oc.unit)
    e = np.argwhere(edge)[::7, ::-1] / k + [x0, y0]
    B = f(e)
    X0, Y0 = np.floor(B.min(0) - 3).astype(int)
    X1, Y1 = np.ceil(B.max(0) + 3).astype(int)
    s = 4.
    gx, gy = np.arange(X0, X1 + s, s), np.arange(Y0, Y1 + s, s)
    G = w(np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)).reshape(len(gy), len(gx), 2).astype(np.float32)
    H, W = (Y1 - Y0) * k, (X1 - X0) * k
    u, v = np.meshgrid((np.arange(W) + .5) / k / s, (np.arange(H) + .5) / k / s)
    G = cv2.remap(G, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mx, my = [((G[..., i] - q) * k - .5).astype(np.float32) for i, q in enumerate((x0, y0))]
    img = cv2.remap(b, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).clip(0, 1)
    al = cv2.remap(cv2.GaussianBlur(m.astype(np.float32), (0, 0), .5 * k), mx, my, cv2.INTER_LINEAR, borderValue=0)
    # light of the neutral picture
    q = np.asarray(p['img'], np.float32)
    F, V = np.zeros((H, W, 3), np.float32), np.zeros((H, W), bool)
    dx, dy = int(round((p['ox'] - X0) * k)), int(round((p['oy'] - Y0) * k))
    Y, X = slice(max(dy, 0), min(H, dy + q.shape[0])), slice(max(dx, 0), min(W, dx + q.shape[1]))
    t = q[Y.start - dy:Y.stop - dy, X.start - dx:X.stop - dx]
    vis = t[..., 3] > .9
    if p.get('hid') is not None:
        vis &= p['hid'][Y.start - dy:Y.stop - dy, X.start - dx:X.stop - dx] < .5
    F[Y, X], V[Y, X] = t[..., :3], cv2.erode(vis.astype(np.uint8), np.ones((2 * k + 1,) * 2, np.uint8)) > 0
    if o.get('light', True) and V.any():
        r, sm = .12 * oc.unit * k, 4                                    # small pictures are enough for soft light
        S = lambda c: cv2.resize(c.astype(np.float32), (W // sm, H // sm), interpolation=cv2.INTER_AREA)
        both = S((V & (al > .5)).astype(np.float32)) > .9
        g = low(S(F), both, r / sm) / np.maximum(low(S(img), both, r / sm), .05)
        g = np.clip(cv2.GaussianBlur(g, (0, 0), r / sm), .45, 1.35)
        img = (img * cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)).clip(0, 1)
    t = float(o.get('ink', 1.5))
    D = cv2.distanceTransform((al > .5).astype(np.uint8), cv2.DIST_L2, 5) / k
    i = np.clip((t - D) * k * .5 + .5, 0, 1)[..., None]
    img = img * (1 - i) + rgb(o.get('line', '#1c0b26')) * i
    A = np.clip((al - .5) * .35 * k * 2.5 + .5, 0, 1)
    out = {q: v for q, v in p.items() if q not in ('hid', 'img')}
    return {**out, 'img': np.dstack([img, A]).astype(np.float32), 'ox': float(X0), 'oy': float(Y0), 'res': k}
