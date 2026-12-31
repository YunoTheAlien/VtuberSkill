"""Pulling a finished drawing apart.

1. Every part gets one or more strokes along its middle. All strokes flood outward at once; the flood stops at drawn lines and
   colour edges, so two parts meet on the line between them.
2. A drawn outline belongs to the part in front. The part behind loses it and is continued below.
3. What another part covers is completed: strands continue along their own direction, cloth and skin smoothly.
4. Thin features painted on something (brow, lash, mark, nose) are lifted off: what differs from the completed parts behind them.
Colours come only from the seen area of the part itself, never from a neighbour.

"cut" of a part in oc.json, all in canonical px. '.*' rows are written for '.l' and mirrored for '.r' (about "axis" of the cut, or
"cutaxis" of the file, or the axis); a dict under "r" replaces single keys for the right side, in its own true coordinates.
  stroke  [[x, y], ...] or a list of such: flood seeds; first point = root, last point = tip of a strand
  start   [[x, y], ...]: hidden beginning of a lock below other parts, joined before the first point of the stroke. Not a flood seed. Lets a
          lock swing from its true root and be complete there
  end     [[x, y], ...]: the same for an end that lies below other parts, joined after the last point of the stroke
  seed    more flood seeds that say nothing about the shape: visible areas of the lock beside the parts that cross it
  poly    closed smooth curve(s): the part is this area as far as only parts behind it lie there ("sharp": true keeps corners)
  band    [[x, y, width], ...] or a list: the same as poly, given as a brush line
  pick    [colour, tolerance]: only pixels of about this colour inside poly or band (stripes, laces, buttons)
  on      names or "hair": poly/band/pick take only pixels that belong to these parts
  lift    true: alpha from the difference to everything behind (soft thin features); goes on below what covers it
  sign    "dark" or "light": lift only what is darker or lighter than what lies behind
  exact   the outline of a small feature, given exactly: closed curves (sharp points stay sharp) or brush lines [x, y, width]. The best way for
          lashes, brows, creases and marks: read the points from the picture at 20x. Alpha is this outline; the paint is the picture's own
          where it is seen and goes on below what covers it. "core": true: colour from the middle of the lines, so no skin stays in soft edges;
          "profile": true: a band with one paint across its width all along (brows)
  shape   full outline including what is hidden (a point given twice is a corner); "face" = template face outline fitted to the visible jaw.
          For a lock whose predicted outline is wrong (wide locks that others cross): draw the complete lock, root and tip included
  reach   px the part continues below the parts in front of it (when there is no shape); for a lock of hair: how far it widens there,
          and "top": how far it goes on before its first point (default: the same). 0: only what is seen
  ink     false: no drawn line along the hidden edges of a lock
  fill    "strand" or "smooth" (default by role); "guide": line(s) that give the direction when it is not the stroke
  tone    [name, factor]: paint of another lock for the hidden area, times the factor; for locks that show little more than their own line
  outline [colour or "ink", width]: line drawn along hidden edges
  from    names of parts whose colours fill a part that is not visible at all (needs shape); "shade": factor for the colour
  draw    {"curve": [[x, y, width], ...], "color": "#rrggbb"} or a list: painted anew
  barrier line(s) the flood does not cross, where the drawing has no line between two parts
  finished  false: a finished picture of this lock or item in art/locks is not used
  view    name of another picture of oc.json "source": the part is cut from there; "not": strokes on things that do not belong to it;
          "within": true keeps it inside the outline of the neutral picture; "home": where a part that is only seen in a side
          picture hides in the neutral pose (see views.py)
  trim    px: spurs thinner than twice this are taken off a smooth outline (stockings, sleeves)
  borrow  paint of the whole part from another drawn view (borrow.py)
  under   names of locks: a plain dark layer below them, their joined outline `less` px smaller (default 3). It shows only when they swing
          apart, instead of skin or background. "into": [part, px]: it also goes on below that part (for a layer behind the face: closes
          the gap beside the far cheek). "shade": tone (default .6). Names without side mean the same side
  plain, mend, repeat, slat, tuft, strands, melt: clean skin, cloth without the imprint of a tag, zips and chains, pleats, bundles of back hair,
          strands in the shade, a root without outline; all explained in plain.py
  strip   "Face": outline of the turned face as a strip of its own (role faceline)
  trace   piece of a side drawing (side.py); a fallback for things that no front view shows
  even    {"size": 5, "share": .85, "rim": .22}: hard bands of shade become soft gradients (side.py)
  flow    false: the outline of a lock stays as given or drawn; otherwise it is fitted once more over the whole length (flow.py). "wave": px of bends
          that stay as drawn curls
  eye, mouth, shadow: made by the builders in face.py and by shadow() below
  root, tip, soft   strand ends and softness for the sway"""
import copy, math
import numpy as np
import cv2
from scipy import ndimage as nd
from .config import base, side

HAIR = ('fringe', 'bang', 'sidelock', 'crown', 'flick', 'hang', 'backhair', 'nape', 'scalp', 'pigtail')
STRAND = HAIR + ('animaltail',)


# ---------------------------------------------------------------------------------------------------- small tools
def smooth_curve(p, closed=False, step=1.0):
    """Catmull-Rom curve through the points, about one point per `step`"""
    p = np.asarray(p, float)
    if len(p) < 3:
        n = max(2, int(np.linalg.norm(p[-1, :2] - p[0, :2]) / step) + 1)
        return p[0] + (p[-1] - p[0]) * np.linspace(0, 1, n)[:, None]
    q = np.concatenate([p[-1:], p, p[:2]]) if closed else np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    o = []
    for a, b, c, d in zip(q[:-3], q[1:-2], q[2:-1], q[3:]):
        if np.abs((c - b)[:2]).max() < 1e-9:                        # a corner given twice: a curve through it would shoot out as a spike
            o.append(b[None])
            continue
        n = max(2, int(np.linalg.norm((c - b)[:2]) / step) + 1)
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        o.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.concatenate(o + ([] if closed else [p[-1:]]))


def many(v):
    """one list of points or a list of lists -> list of lists"""
    return [] if v is None or len(v) == 0 else ([v] if np.ndim(v[0][0]) == 0 else v)


def color(c, oc=None):
    if isinstance(c, str):
        c = (oc.c.get('ink', '#0a0410') if oc else '#0a0410') if c == 'ink' else c
        c = c.lstrip('#')
        return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255
    c = np.asarray(c, np.float32)
    return c / 255 if c.max() > 1 else c


def raster(polys, shape, k, sharp=False, off=(0, 0)):
    """soft-edged mask of closed curves"""
    m = np.zeros(shape, np.uint8)
    for p in polys:
        q = np.asarray(p, float) if sharp else smooth_curve(p, True, .5)
        cv2.fillPoly(m, [np.round((q[:, :2] - off) * k * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return m.astype(np.float32) / 255


def pointed(p, turn=65., step=.4):
    """closed curve through the points, smooth except where the outline turns by more than `turn` degrees at a point"""
    p = np.asarray(p, float)[:, :2]
    p = p[np.linalg.norm(p - np.roll(p, 1, 0), axis=1) > 1e-6]
    a, b = p - np.roll(p, 1, 0), np.roll(p, -1, 0) - p
    j = np.nonzero(np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))) > turn)[0]
    if not len(j):
        return smooth_curve(p, True, step)
    o = []
    for i, e in zip(j, np.roll(j, -1)):
        o.append(smooth_curve(p[(i + np.arange(((e - i) % len(p) or len(p)) + 1)) % len(p)], False, step)[:-1])
    return np.concatenate(o)


def exact_mask(curves, shape, k, off=(0, 0)):
    """soft-edged mask of exact outlines: closed curves, or brush lines where the points have a width"""
    m = np.zeros(shape, np.float32)
    for l in many(curves):
        m = np.maximum(m, brush([l], shape, k, off) if len(l[0]) > 2 else raster([pointed(l)], shape, k, True, off))
    return m


def brush(curves, shape, k, off=(0, 0)):
    """soft-edged mask of tapered strokes; every curve point is x, y, width"""
    m, s = np.zeros(shape, np.float32), 2
    for c in curves:
        q = smooth_curve(c, False, .12)
        r = np.maximum(q[:, 2], 0) / 2 * k * s
        x = (q[:, :2] - off) * k * s
        lo, hi = np.floor((x.min(0) - r.max() - 4) / s).astype(int), np.ceil((x.max(0) + r.max() + 4) / s).astype(int)
        lo, hi = np.maximum(lo, 0), np.minimum(hi, [shape[1], shape[0]])
        if (hi <= lo).any():
            continue
        t = np.gradient(x, axis=0)
        n = np.stack([-t[:, 1], t[:, 0]], 1) / np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
        a = np.zeros(((hi[1] - lo[1]) * s, (hi[0] - lo[0]) * s), np.uint8)
        P, Q = x + n * r[:, None] - lo * s, x - n * r[:, None] - lo * s
        for i in range(0, len(P) - 1, 4):                          # short pieces: no holes where a bent stroke crosses itself
            j = min(i + 5, len(P))
            cv2.fillPoly(a, [np.round(np.concatenate([P[i:j], Q[i:j][::-1]]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        a = cv2.resize(a, (hi[0] - lo[0], hi[1] - lo[1]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        b = m[lo[1]:hi[1], lo[0]:hi[0]]
        b[:] = np.maximum(b, a)
    return m


def disc(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r + r * .5).astype(np.uint8)


def grow(m, r):
    """mask larger by r texels (smaller when negative)"""
    m = m.astype(np.uint8)
    if r < 0:
        return cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1] > -r
    return cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) <= r if m.any() else m > 0


def line_strength(rgb, k, width=3.4):
    """how much darker a pixel is than its surroundings, 0..1, for dark structures up to `width` px wide; works on dark cloth too"""
    L = (rgb @ np.array([.3, .59, .11], np.float32)).astype(np.float32)
    c = cv2.morphologyEx(L, cv2.MORPH_CLOSE, disc(max(2, int(width * k / 2))))
    return (c - L) / (c + .08)


def push_pull(rgb, m):
    """colours of the known area spread smoothly over the rest (pyramid of weighted means)"""
    m = m.astype(np.float32)
    c = [np.dstack([rgb * m[..., None], m])]
    while min(c[-1].shape[:2]) > 2:
        c.append(cv2.pyrDown(c[-1]))
    q = c[-1][..., :-1] / np.maximum(c[-1][..., -1:], 1e-6)
    for a in c[-2::-1]:
        u = cv2.resize(q, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR).reshape(a.shape[0], a.shape[1], -1)
        w = np.clip(a[..., -1:] * 1.5, 0, 1)
        q = u * (1 - w) + a[..., :-1] / np.maximum(a[..., -1:], 1e-6) * w
    return np.where(m[..., None] > .5, rgb, q).astype(np.float32)


def nearest(v, m):
    """every pixel takes the value of the nearest pixel of mask m"""
    _, l = cv2.distanceTransformWithLabels((~m).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    c = np.zeros((l.max() + 1, *v.shape[2:]), v.dtype)
    c[l[m]] = v[m]
    return c[l]


def joined(shape, seen, cover, al, k, off, sharp=False, most=6., soft=12.):
    """the given outline moved so that it meets the drawn edge where the drawn edge goes below a covering part: no step at the crossing"""
    out = []
    edge = seen & grow(al < .5, 1.01) & grow(cover, 1.4 * k)
    q, w = nd.label(edge, np.ones((3, 3)))
    if not w:
        return many(shape)
    far = cv2.distanceTransform((~cover).astype(np.uint8), cv2.DIST_L2, 5)
    J = []
    for j in range(1, w + 1):
        y, x = np.nonzero(q == j)
        a = np.argmin(far[y, x])                                    # the last drawn point of the edge
        J.append(((x[a] + .5) / k + off[0], (y[a] + .5) / k + off[1]))
    for l in many(shape):
        p = np.asarray(l, float)[:, :2] if sharp else smooth_curve(l, True, 1.)[:, :2]
        if sharp:
            n_ = np.maximum(np.hypot(*(np.roll(p, -1, 0) - p).T).astype(int), 1)
            p = np.concatenate([a + (b - a) * np.linspace(0, 1, m, endpoint=False)[:, None] for a, b, m in zip(p, np.roll(p, -1, 0), n_)])
        W, D = np.zeros(len(p)), np.zeros((len(p), 2))
        for a in J:
            d = np.hypot(p[:, 0] - a[0], p[:, 1] - a[1])
            i = int(np.argmin(d))
            if .3 < d[i] < most:
                g = np.exp(-(np.hypot(p[:, 0] - p[i, 0], p[:, 1] - p[i, 1]) / soft) ** 2)
                W += g
                D += g[:, None] * (np.array(a) - p[i])
        out.append((p + D / np.maximum(W, 1)[:, None]).tolist())
    return out


def strand_coords(strokes, h, w, k, off, ext=60):
    """for every pixel: way along the nearest stroke, distance across it, way beyond its last point (texels), number of the stroke; and
    the length of every stroke. Strokes are prolonged at both ends."""
    P, S, N, T, I, G, b0 = [], [], [], [], [], [], 0.
    for j, s in enumerate(strokes):
        q = (smooth_curve(np.asarray(s, float)[:, :2], False, 1.) - off) * k
        a, b = q[0] - q[min(4, len(q) - 1)], q[-1] - q[-min(5, len(q))]
        a, b = a / max(np.linalg.norm(a), 1e-6), b / max(np.linalg.norm(b), 1e-6)
        e = np.arange(ext, 0, -1)[:, None] * k * 1.
        q = np.concatenate([q[0] + a * e, q, q[-1] + b * e[::-1]])
        t = np.gradient(q, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        P.append(q), S.append(d + b0), N.append(np.stack([-t[:, 1], t[:, 0]], 1)), T.append(d - d[-1] + ext * k), I.append(np.full(len(q), j)), G.append(t)
        b0 += d[-1] + 1000 * k
    P, S, N, T, I, G = [np.concatenate(v) for v in (P, S, N, T, I, G)]
    L = {j: float(S[I == j].max() - S[I == j].min()) - 2 * ext * k for j in np.unique(I)}
    from scipy.spatial import cKDTree
    yy, xx = np.mgrid[0:h, 0:w]
    X = np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float32)
    _, i = cKDTree(P).query(X, workers=-1)
    r = np.clip(((X - P[i]) * G[i]).sum(1), -k, k)                  # between two points of the stroke
    return (S[i] + r).reshape(h, w), ((X - P[i]) * N[i]).sum(1).reshape(h, w), (T[i] + r).reshape(h, w), I[i].reshape(h, w), L


def profile(n, n0):
    """half width of a typical lock along its way, 1 at the widest place: round root, belly, long tapered tip"""
    x = np.clip((np.arange(n) - n0) / max(n - 1 - n0, 1), 0, 1)
    return np.interp(x, [0, .15, .35, .55, .75, .9, 1], [.72, .9, 1, .95, .72, .38, 0])


def fit_edge(seen, own, least, most, prior, tip, stiff=40., pull=8e-4):
    """one edge of a lock over the whole length (distance from the stroke, outward positive). seen: where the visible paint ends; own: bins
    where that is the lock's own drawn edge; elsewhere the edge lies hidden: between `least` and `most`, smooth and near the usual form.
    Both limits are part of the fit: cutting the finished curve at a limit would leave steps in the outline"""
    n = len(seen)
    D = np.zeros((n - 2, n))
    i = np.arange(n - 2)
    D[i, i], D[i, i + 1], D[i, i + 2] = 1, -2, 1
    A0, b0 = stiff * D.T @ D + pull * np.eye(n), pull * prior
    w = own.astype(float)
    w[-1] = 60. if tip else w[-1]
    v = np.where(own, seen, 0.)
    v[-1] = 0. if tip else v[-1]
    low, high, least, most = np.zeros(n, bool), np.zeros(n, bool), np.nan_to_num(least, nan=-1e3), np.nan_to_num(most, nan=1e3)
    for _ in range(20):
        e = np.linalg.solve(A0 + np.diag(w + (low | high)), b0 + w * v + low * least + high * most)
        q = ~own & (least > -1e2) & ((e < least) | (low & (e <= least + .05)))
        r = ~own & (most < 1e2) & ((e > most) | (high & (e >= most - .05))) & ~q
        if (q == low).all() and (r == high).all():
            break
        low, high = q, r
    return e


def lock_shape(seen, cover, su, k, wide=12., root=12., slope=.4, margin=6.):
    """the whole lock, so that it can swing without showing a frayed end or a hole. Its own drawn edges are followed closely; where a part
    in front hides an edge, the predicted edge goes on below it: smooth, with the usual form of a lock, at least `margin` px behind the
    border (never more than `wide`). It begins with a round root before the first point of the stroke and closes in a point at the last one.
    -> mask of the full shape, distance of every pixel inside from its edges (px), place along the lock 0..1 and across it -1..1"""
    s, u, over, num, length = su
    out, dist = np.zeros(seen.shape, bool), np.zeros(seen.shape, np.float32)
    way, across = np.zeros(seen.shape, np.float32), np.zeros(seen.shape, np.float32)
    for j, ln in length.items():
        m = num == j
        n0, n1 = int(math.ceil(root)), int(round(ln / k))           # bins of 1 px: root cap, stroke
        t = (over + ln) / k + n0                                    # n0 at the first point, n0 + n1 at the last
        z = m & (np.abs(t - n0 - n1) < 1.5)                         # does something cut the lock off before its point?
        w = z & seen
        e = np.ptp(u[w]) / k if w.any() else 0.
        n = n0 + n1 + 1 + (int(min(1.3 * e, 16)) if e > 3 and (m & cover & (np.abs(t - n0 - n1 - 2) < 1.5) & (np.abs(u) < e * k)).any() else 0)
        use = m & (t >= 0) & (t < n)
        if n1 < 3 or not (use & seen).any():
            continue
        q = use & seen
        b, v = t[q].astype(int), u[q] / k
        o = np.lexsort((v, b))
        b, v = b[o], v[o]
        e, c = np.unique(b, return_index=True)
        c = np.append(c, len(b))
        lo, hi = np.full(n, np.nan), np.full(n, np.nan)
        q = use & ~seen & ~cover                                    # open space beside the lock
        b_, v_ = t[q].astype(int), u[q] / k
        o = np.lexsort((v_, b_))
        b_, v_ = b_[o], v_[o]
        for g, a, z in zip(e, c[:-1], c[1:]):
            if z - a > .8 * k * k:                                  # the widest run of seen paint; a part that lies over it does not end it
                w = v[a:z]
                cut = np.nonzero(np.diff(w) > 1.5)[0]
                if len(cut):
                    f_ = v_[np.searchsorted(b_, g):np.searchsorted(b_, g + 1)]
                    cut = np.array([j_ for j_ in cut if np.searchsorted(f_, w[j_ + 1]) - np.searchsorted(f_, w[j_]) > .2 * (w[j_ + 1] - w[j_]) * k * k], int)
                if len(cut):
                    p = np.concatenate([[0], cut + 1, [len(w)]])
                    r = np.argmax(np.diff(p))
                    w = w[p[r]:p[r + 1]]
                lo[g], hi[g] = w[int(.02 * len(w))], w[len(w) - 1 - int(.02 * len(w))]
        ok = np.isfinite(lo)
        if ok.sum() < 3:
            continue
        x = np.arange(n)
        f = lambda w: nd.median_filter(np.interp(x, x[ok], w[ok]), 5, mode='nearest')
        lo, hi = f(lo), f(hi)
        T = np.clip(t, 0, n - 1)
        I, U = T.astype(int), u / k
        own = []
        for edge, g in ((lo, -1), (hi, 1)):                         # is the lock's edge its own, or the edge of what lies over it?
            d = (U - edge[I]) * g
            z = use & (d > .2) & (d < 2.6)
            a = np.bincount(I[z], minlength=n)
            c_ = np.bincount(I[z & cover], minlength=n) / np.maximum(a, 1)
            v = (c_ < .5) & ok & (a > 0)
            own.append(nd.binary_opening(np.pad(v, 3, mode='edge'), np.ones(5))[3:-3])
        hidden_tip = n > n0 + n1 + 1 or not ok[-4:].any()
        width = hi - lo
        full = np.where(ok, width, 0)
        both = own[0] & own[1]
        W = max(np.quantile(width[both], .9) if both.sum() > 8 else 0., np.quantile(full[ok], .8)) / 2        # half of its widest place
        mid = nd.gaussian_filter1d((lo + hi) / 2, 4, mode='nearest') * np.clip((n - 1 - x) / 12, 0, 1)
        E = []
        for edge, g, v in ((lo, -1, own[0]), (hi, 1, own[1])):
            far = np.abs(x[:, None] - np.nonzero(v)[0][None]).min(1) if v.any() else np.full(n, 99.)
            seen_ = edge * g
            least = np.where(ok, seen_, np.nan) + np.minimum(np.minimum(margin, wide), slope * np.maximum(far - 1, 0)) * np.clip((n - 1 - x) / 16, 0, 1)
            most = np.where(ok, np.where(ok, seen_ + wide, -1e3)[None] - .8 * np.abs(x[:, None] - x[None]), -1e3).max(1)      # a far edge reaches on beside itself
            E.append(fit_edge(seen_, v, least, np.where(ok, most, np.nan), W * profile(n, n0) + mid * g, True))
        h0, c0 = (E[0] + E[1]) / 2, (E[1] - E[0]) / 2
        h = np.maximum(h0, .3 * np.clip((n - 1 - x) / 6, 0, 1)) * np.sqrt(np.clip(1 - ((n0 - x) / max(n0, 1)).clip(0, 1) ** 2, 0, 1))
        l, r = np.interp(T, x, c0 - h), np.interp(T, x, c0 + h)
        d = np.minimum(U - l, r - U)
        z = use & (d > 0)
        out |= z
        dist = np.where(z, np.maximum(dist, d), dist)
        way, across = np.where(z, T / (n - 1), way), np.where(z, 2 * (U - l) / np.maximum(r - l, 1e-3) - 1, across)
    return out, dist, way.astype(np.float32), across.astype(np.float32)


def drawn_lock(full, su, k):
    """the same values as lock_shape for a lock whose complete outline was drawn by hand"""
    s, u, over, num, length = su
    way, across = np.zeros(full.shape, np.float32), np.zeros(full.shape, np.float32)
    dist = cv2.distanceTransform(np.pad(full.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1] / k
    for j, ln in length.items():
        m = full & (num == j)
        if m.any():
            t = (over + ln)[m] / k
            i = np.round(t - t.min()).astype(int)
            lo, hi = nd.minimum(u[m], i, np.arange(i.max() + 1)), nd.maximum(u[m], i, np.arange(i.max() + 1))
            way[m], across[m] = (t - t.min()) / max(np.ptp(t), 1e-3), 2 * (u[m] - lo[i]) / np.maximum(hi[i] - lo[i], 1e-3) - 1
    return full, dist, way, across


def strand_width(seen, near, s, u, over, k, margin=1.5, tip=1.5):
    """area a strand may occupy: at every point along the stroke between its own two edges; where an edge is not seen, the width
    found nearest along the strand holds. The last point of the stroke is the tip: nothing goes on beyond it"""
    q, near = 3 * k, near & (over < tip * k)
    i = (s / q).astype(int)
    n = int(i.max()) + 1
    lo, hi = np.full(n, np.nan), np.full(n, np.nan)
    j, v = i[seen], u[seen]
    if len(j) == 0:
        return near
    o = np.lexsort((v, j))
    j, v = j[o], v[o]
    e, c = np.unique(j, return_index=True)
    c = np.append(c, len(j))
    for g, a, b in zip(e, c[:-1], c[1:]):
        if b - a > k:
            lo[g], hi[g] = v[a + int(.02 * (b - a))], v[b - 1 - int(.02 * (b - a))]
    ok = np.isfinite(lo)
    if not ok.any():
        return near
    x = np.arange(n)
    f = lambda w: nd.gaussian_filter1d(w[ok][np.abs(x[:, None] - x[ok][None]).argmin(1)] if n < 4000 else np.interp(x, x[ok], w[ok]), 1.5)
    g = lambda w: np.interp(s.ravel() / q, x + .5, f(w)).reshape(s.shape)
    return near & (u >= g(lo) - margin * k) & (u <= g(hi) + margin * k)


def strand_fill(img, known, want, strokes, k, off, su=None):
    """continue a strand: every unseen pixel takes the value found at the same place across the strand, nearest along it"""
    h, w = known.shape
    s, u = (su if su is not None else strand_coords(strokes, h, w, k, off))[:2]
    q = known | want
    if not known.any() or not want.any():
        return img
    a, b = ((s - s[q].min()) / 3).astype(int), (u - u[q].min()).astype(int)
    a, b = np.where(q, a, 0), np.where(q, b, 0)
    nh, nw, nc = int(a.max()) + 1, int(b.max()) + 1, img.shape[2]
    if nh * nw > 6e7:                                              # strokes far apart: not worth it
        return push_pull(img, known)
    i = a[known] * nw + b[known]
    n = np.bincount(i, minlength=nh * nw).astype(np.float32)
    T = np.stack([np.bincount(i, img[known][:, c], nh * nw) for c in range(nc)], 1) / np.maximum(n, 1)[:, None]
    m = (n > 0).reshape(nh, nw)
    _, (iy, ix) = nd.distance_transform_edt(~m, sampling=(1, 4), return_indices=True)      # along counts less than across
    T = T.reshape(nh, nw, nc)[iy, ix].astype(np.float32)
    T = np.where(m[..., None], T, cv2.GaussianBlur(T, (0, 0), sigmaX=1.2, sigmaY=5).reshape(nh, nw, nc))
    o = img.copy()
    o[want] = T[a[want], b[want]]
    return o


def swatch(rgb, good, way, across, nw=48, na=20):
    """paint of a lock as a table over its form: rows from root to tip, columns from edge to edge; gaps filled from the nearest place"""
    i = np.clip((way[good] * nw).astype(int), 0, nw - 1) * na + np.clip(((across[good] + 1) / 2 * na).astype(int), 0, na - 1)
    n = np.bincount(i, minlength=nw * na)
    T = np.stack([np.bincount(i, rgb[good][:, c], nw * na) for c in range(3)], 1) / np.maximum(n, 1)[:, None]
    m = (n > 3).reshape(nw, na)
    if not m.any():
        return None
    _, (y, x) = nd.distance_transform_edt(~m, sampling=(1, 1.5), return_indices=True)
    return cv2.GaussianBlur(T.reshape(nw, na, 3)[y, x].astype(np.float32), (0, 0), sigmaX=.6, sigmaY=1.5)


def lay(T, way, across):
    """a table of swatch() laid into another lock"""
    h, w = T.shape[:2]
    return cv2.remap(T, ((across + 1) / 2 * w - .5).astype(np.float32), (way * h - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def along(a, m, su, k, win=7.):
    """keeps what runs along a band: median over `win` px along it at every place across (lines that cross the band vanish)"""
    s, u = su[:2]
    q = m & (np.abs(u) < 12 * k)
    if not q.any():
        return a
    i, j = ((s - s[q].min()) / 2).astype(int), (u - u[q].min()).astype(int)
    i, j = np.where(q, i, 0), np.where(q, j, 0)
    nh, nw = int(i.max()) + 1, int(j.max()) + 1
    n = np.bincount(i[q] * nw + j[q], minlength=nh * nw)
    T = np.where(n > 0, np.bincount(i[q] * nw + j[q], a[q], nh * nw) / np.maximum(n, 1), np.nan).reshape(nh, nw)
    w = int(win * k / 2) | 1
    P = np.pad(T, ((w // 2, w // 2), (0, 0)), constant_values=np.nan)
    W = np.lib.stride_tricks.sliding_window_view(P, w, 0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        M = np.nan_to_num(np.nanmedian(W[..., ::3], -1))
    M = nd.maximum_filter(M, (1, 3))
    return np.where(q, np.minimum(a, np.clip(M[i, j] * 1.5, 0, 1)), 0).astype(np.float32)


def islands(a, share=.02, least=30):
    """alpha without small separate crumbs"""
    q, n = nd.label(a > .12)
    if n < 2:
        return a
    z = nd.sum(a > .12, q, np.arange(n + 1))
    bad = z < max(least, share * z[1:].max())
    bad[0] = False
    return np.where(grow(bad[q], 2) & ~grow(~bad[q] & (q > 0), 1), 0, a)


def cast(H, seen, look, k, enough=.35):
    """the shadow of the hair as a drawing has it: the outline of the hair, widened and moved a little. Found from the shadow that is seen in the area
    `look`; None when they do not agree"""
    m = lambda q: q[k // 2::k, k // 2::k]
    h, a, l = m(H).astype(np.uint8), m(seen), m(look)
    if (a & l).sum() < 40:
        return None
    best = (0,)
    for r in range(0, 7):
        g = cv2.dilate(h, disc(r)) if r else h
        for y in range(-2, 11):
            for x in range(-6, 7):
                q = (np.roll(g, (y, x), (0, 1)) > 0) & l
                best = max(best, ((q & a).sum() / max((q | (a & l)).sum(), 1), -r, -abs(x), x, y))
    if best[0] < enough:
        return None
    return np.roll(grow(H, -best[1] * k), (best[4] * k, best[3] * k), (0, 1)).astype(np.float32)


def radial_fill(rgb, known, want, e, k, off):
    """round things (iris): an unseen pixel takes the colour at the same distance from the centre, at the nearest angle"""
    h, w = known.shape
    y, x = np.mgrid[0:h, 0:w]
    X, Y = ((x + .5) / k + off[0] - e[0]) / e[2], ((y + .5) / k + off[1] - e[1]) / e[3]
    r, t = np.hypot(X, Y), np.arctan2(Y, X)
    nr, nt = int(max(e[2], e[3]) * k * 1.3), 360
    a, b = np.minimum((r * nr / 1.3).astype(int), nr - 1), ((t + math.pi) / (2 * math.pi) * nt).astype(int) % nt
    i = a[known] * nt + b[known]
    n = np.bincount(i, minlength=nr * nt).astype(np.float32)
    T = np.stack([np.bincount(i, rgb[known][:, c], nr * nt) for c in range(3)], 1) / np.maximum(n, 1)[:, None]
    m = (n > 0).reshape(nr, nt)
    T, m = np.tile(T.reshape(nr, nt, 3), (1, 3, 1)), np.tile(m, (1, 3))
    _, (iy, ix) = nd.distance_transform_edt(~m, sampling=(3, nr * 2 * math.pi / nt * .5), return_indices=True)
    T = T[iy, ix].astype(np.float32)
    T = np.where(m[..., None], T, cv2.GaussianBlur(T, (0, 0), sigmaX=6, sigmaY=.8))[:, nt:2 * nt]
    o = rgb.copy()
    o[want] = T[a[want], b[want]]
    return o


def unblend(p, b, region, floor=.05, core=.72, col=None, sign=0):
    """p = feature over background b -> feature colour and alpha. The colour of the feature is taken from where it differs most.
    sign: -1 only what is darker than the background, 1 only what is lighter"""
    d = np.sqrt(((p - b) ** 2).sum(-1))
    if sign:
        d = np.where((p - b).sum(-1) * sign > 0, d, 0)
    d = np.where(region > .02, d, 0)
    if d.max() < .03:
        return np.zeros(p.shape[:2] + (4,), np.float32)
    top = cv2.dilate(cv2.GaussianBlur(d, (0, 0), .8), disc(9))
    c = (d > core * top) & (d > .25 * np.quantile(d[d > .03], .95)) & (region > .5)
    f = np.broadcast_to(color(col), p.shape).astype(np.float32) if col is not None else push_pull(nearest(p, c), c) if c.any() else p
    v = f - b
    a = ((p - b) * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-4)
    a = np.clip((np.clip(a, 0, 1) - floor) / (.97 - floor), 0, 1) * np.clip(region, 0, 1)
    a = np.where((p - b).sum(-1) * sign < 0, 0, a) if sign else a
    out = np.where(a[..., None] > .97, p, f)
    return np.dstack([out, a]).astype(np.float32)


def rest_opacity(oc, n, turn=0):
    """opacity of a part in the neutral pose, or in the pose of a side picture"""
    v = dict(turn=turn, aturn=abs(turn), far=abs(turn), bturn=turn, eye=1, crease=1, open=0, pout=0)
    o = 1.
    for c, q in oc[n]['fade']:
        o *= float(np.interp(v.get(c, oc.shows.get(c, {}).get('default', 0.)), [a for a, _ in q], [b for _, b in q]))
    return o


# ---------------------------------------------------------------------------------------------------- cut data
LISTS = ('stroke', 'start', 'end', 'seed', 'poly', 'shape', 'barrier', 'band', 'not', 'guide', 'exact')


def lock_line(c):
    """strokes of a part with the hidden beginning and the hidden end of the first one"""
    l = [list(q) for q in many(c.get('stroke'))]
    if l:
        l[0] = [list(q) for q in c.get('start') or []] + l[0] + [list(q) for q in c.get('end') or []]
    return l


def resolve(oc, n):
    """cut data of a part, right side mirrored"""
    c = oc[n].get('cut')
    if not c:
        return None
    c, s = copy.deepcopy(c), side(n)
    more = c.pop(s, {}) if s in ('l', 'r') else {}
    for q in ('l', 'r'):
        c.pop(q, None) if isinstance(c.get(q), dict) else None
    if s == 'r' and any(r[0] == base(n) + '.*' for r in oc.c['parts']):
        ax = c.get('axis', oc.c.get('cutaxis', oc.cx))
        f = lambda p: [2 * ax - p[0], *p[1:]]
        for q in LISTS:
            if c.get(q) and not isinstance(c[q], str):
                c[q] = [f(p) for p in c[q]] if np.ndim(c[q][0][0]) == 0 else [[f(p) for p in l] for l in c[q]]
        for q in ('root', 'tip'):
            if c.get(q):
                c[q] = f(c[q])
        if c.get('draw'):
            c['draw'] = [{**d, 'curve': [f(p) for p in d['curve']]} for d in (c['draw'] if isinstance(c['draw'], list) else [c['draw']])]
        turn = lambda v: [f(p) for p in v] if np.ndim(v[0][0]) == 0 else [[f(p) for p in l] for l in v]
        for q, keys in (('plain', ('shape', 'keep')), ('gentle', ('along',)), ('calm', ('area',))):
            if isinstance(c.get(q), dict) and q not in more:
                c[q] = {**c[q], **{w: turn(c[q][w]) for w in keys if isinstance(c[q].get(w), list) and c[q][w]}}
                if c[q].get('open'):                                # boxes x0, y0, x1, y1
                    c[q]['open'] = [[2 * ax - b[2], b[1], 2 * ax - b[0], b[3]] for b in c[q]['open']]
    c.update(more)
    if c.get('twin'):                                               # the same lock in a side picture: its line stands in the marks of that picture
        from .views import turns, strand_of
        t, w = turns(oc)[c['view']], resolve(oc, c['twin']) or {}
        l, seeds = strand_of(t, c['twin']), t.get('seeds', {}).get(c['twin'])
        if l is None:                                               # no strand: its cut data go the way of the part
            c = {**(moved(oc, w, c['view'], c['twin']) or {}), **c, **({'stroke': seeds, 'seed': None} if seeds else {})}
        elif l.get('hidden'):
            raise ValueError(f'{n}: {c["twin"]} is not seen in picture {c["view"]}, it cannot have a twin there')
        else:
            c = {'reach': w['reach'] if 'reach' in w else None, 'stroke': l['line'], 'start': l.get('start'), 'seed': seeds, **c}
        c = {'home': 'twin', **c, **t.get('cut', {}).get(c['twin'], {})}
        c = {q: v for q, v in c.items() if v is not None}
    return c


def moved(oc, c, v, n):
    """cut data of part n carried over into the side picture v"""
    from .views import way
    W = way(oc, v, n)
    if W is None:
        return None
    def f(l):
        q = np.asarray([p[:2] for p in l], float)
        r = W(q)
        g = np.sqrt(np.abs(np.linalg.det(W.scale(q)))) if len(l[0]) > 2 else None
        return [[*map(float, r[i]), *([p[2] * float(g[i])] if len(p) > 2 else [])] for i, p in enumerate(l)]
    c = {q: z for q, z in c.items() if q not in ('not', 'within', 'finished', 'axis')}
    for q in LISTS + ('clip',):
        if c.get(q) and not isinstance(c[q], str):
            c[q] = f(c[q]) if np.ndim(c[q][0][0]) == 0 else [f(l) for l in c[q]]
    for q in ('root', 'tip'):
        if c.get(q):
            c[q] = f([c[q]])[0]
    if c.get('draw'):
        c['draw'] = [{**d, 'curve': f(d['curve'])} for d in (c['draw'] if isinstance(c['draw'], list) else [c['draw']])]
    if c.get('shadow'):
        c['shadow'] = oc.twins.get((c['shadow'], v))
    return c


# ---------------------------------------------------------------------------------------------------- the cutter
class Cutter:
    def __init__(s, oc, rgba, view=None, box=None, verbose=True, order=None, seeds=None, origin=None):
        """rgba: a picture enlarged to oc.texels texels per canonical px, background transparent. box: only this area (faster).
        order: names from back to front where it differs from oc.json; seeds: name -> strokes of parts that are not cut from this picture;
        origin: canonical px at which rgba begins, when it is an area already"""
        s.oc, s.k, s.v, s.view = oc, oc.texels, verbose, view
        s.names, s.seeds = order or oc.parts, seeds or {}
        s.o, s.above = np.array([0, 0]) if origin is None else np.array(origin), None      # above: what covers this layer (layers.py)
        k = s.k
        a = rgba
        if box is not None:
            x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
            x1, y1 = min(a.shape[1] // k, int(box[2])), min(a.shape[0] // k, int(box[3]))
            s.o, a = np.array([x0, y0]), a[y0 * k:y1 * k, x0 * k:x1 * k]
        a = np.asarray(a)
        s.a = a.astype(np.float32) / 255 if a.dtype == np.uint8 else a.astype(np.float32)
        s.H, s.W = s.a.shape[:2]
        s.turn = 0 if view is None else float(oc.c.get('turns', {}).get(view, {}).get('at', 0))
        s.rank = {n: i for i, n in enumerate(s.names)}
        s.hair = [i + 1 for i, n in enumerate(s.names) if n in oc.parts and oc[n]['role'] in HAIR]
        s.spec = {}
        from .face import eye_cut, fit_iris
        from .mouth import mouth_cut
        if view is None:
            for q in 'lr':                                          # both sides become explicit, then the iris is moved onto its rim
                e = oc.c.get('eyes', {}).get(q)
                if e and e.get('iris') and not e.get('fixed'):
                    p = np.asarray(e['open'], float)[:, :2]
                    if (p.min(0) >= s.o).all() and (p.max(0) <= s.o + np.array([s.W, s.H]) / k).all():
                        fit_iris(s, q)
        for n in oc.parts:
            c = oc[n].get('cut')
            c = resolve(oc, n) if c and (not c.get('twin') or c['view'] == view) else None
            if c and c.get('pick'):
                c.setdefault('lift', True)
            if c and c.get('view') == view and not c.get('skip'):
                s.spec[n] = eye_cut(oc, n, c) if c.get('eye') else mouth_cut(oc, n, c) if c.get('mouth') else c

    def inside(s, n):
        """does the part lie wholly in the area that is looked at"""
        c = s.spec[n] if n in s.spec else resolve(s.oc, n)
        if not c:
            return False
        q = [np.asarray(l, float)[:, :2] for q in ('stroke', 'start', 'end', 'poly', 'band', 'shape', 'exact') if not isinstance(c.get(q), str) for l in many(c.get(q))]
        q += [np.asarray(d['curve'], float)[:, :2] for d in (c['draw'] if isinstance(c.get('draw'), list) else [c['draw']] if c.get('draw') else [])]
        if c.get('ellipse'):
            e = c['ellipse']
            q.append(np.array([[e[0] - e[2], e[1] - e[3]], [e[0] + e[2], e[1] + e[3]]]))
        if c.get('shadow'):
            return s.inside(c['shadow'])
        if not q:                                                   # drawn parts of eye and mouth
            m = s.oc.marks
            return bool((np.array([s.oc.cx, m['eye']]) > s.o).all() and (np.array([s.oc.cx, m['chin']]) < s.o + np.array([s.W, s.H]) / s.k).all())
        q = np.concatenate(q)
        return bool((q.min(0) >= s.o - 1).all() and (q.max(0) <= s.o + np.array([s.W, s.H]) / s.k + 1).all())

    def region(s, c, b=None, off=None):
        """soft mask of poly, band and ellipse (over the whole area, or over the slice b that begins at `off`)"""
        S, o = (s.H, s.W) if b is None else (b[0].stop - b[0].start, b[1].stop - b[1].start), s.o if off is None else off
        m = raster(many(c['poly']), S, s.k, c.get('sharp', False), o) if c.get('poly') else np.zeros(S, np.float32)
        if c.get('band'):
            m = np.maximum(m, brush(many(c['band']), S, s.k, o))
        if c.get('ellipse'):
            e = c['ellipse']
            y, x = np.mgrid[0:S[0], 0:S[1]]
            r = np.hypot(((x + .5) / s.k + o[0] - e[0]) / e[2], ((y + .5) / s.k + o[1] - e[1]) / e[3])
            m = np.maximum(m, np.clip((1 - r) * min(e[2], e[3]) * s.k / 1.5 + .5, 0, 1).astype(np.float32))
        if c.get('exact'):                                          # with its soft edge: nothing of it may stay in the paint behind
            m = np.maximum(m, grow(exact_mask(c['exact'], S, s.k, o) > .3, .8 * s.k).astype(np.float32))
        if c.get('clip'):
            m = np.minimum(m, raster(many(c['clip']), S, s.k, False, o))
        return m

    # ---- 1. who owns which pixel
    def label(s):
        """label map of the seen parts (index + 1 in oc.parts, 0 = background)"""
        from skimage.segmentation import watershed
        rgb, al, k = s.a[..., :3], s.a[..., 3], s.k
        s.line = line_strength(rgb, k)
        lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), .3 * k), cv2.COLOR_RGB2LAB)
        g = np.sqrt(sum(cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1) ** 2 for c in range(3))) / 8
        ht = np.maximum(s.line, .5 * np.clip(g / 14, 0, 1))
        fig = al > .5
        seeds, bar = np.zeros((s.H, s.W), np.int32), np.zeros((s.H, s.W), np.uint8)
        pt = lambda p: np.round((np.asarray(p, float)[:, :2] - s.o) * k * 8).astype(np.int32)
        put = lambda l, i, w: cv2.polylines(seeds, [pt(smooth_curve(l, False, 1.) if len(l) > 1 else [l[0], l[0]])], False, i, max(2, int(w * k)), cv2.LINE_8, 3)
        from .views import turns
        for l in many(s.oc.c.get('barriers') if s.view is None else turns(s.oc).get(s.view, {}).get('barriers')) + [l for c in s.spec.values() for l in many(c.get('barrier'))]:
            cv2.polylines(bar, [pt(smooth_curve(l, False, 1.))], False, 255, max(2, k // 2), cv2.LINE_8, 3)
        OTHER = len(s.oc.parts) + 1
        face = next((s.rank[n] + 1 for n in s.oc.by_role('face') if n in s.spec), None)
        for n, c in s.spec.items():                                # the eye opening counts as face, otherwise hair floods in through the lash
            if s.oc[n]['role'] == 'white' and face:
                if c.get('seen'):
                    for l in many(c['seen']):
                        put(l, face, 1.)
                else:
                    seeds[grow(s.region({'poly': c['poly']}) > .5, -1.2 * k)] = face
        for n, c in s.spec.items():
            for l in many(c.get('not')):
                put(l, OTHER, 1.)
            deep = c.get('layer') and s.above is None               # cut from a layer: in the whole picture only its "seen" strokes count
            for l in many(c.get('seen')) if deep else many(c.get('stroke')) + many(c.get('seed')):
                put(l, s.rank[n] + 1, c.get('brush', 1.))
        for n, q in s.seeds.items():
            for l in q:
                put(l, s.rank.get(n, OTHER - 1) + 1, 1.)
        ht = (np.where(bar > 0, 1., ht) * 255).astype(np.uint8)
        seeds[(~fig) | (bar > 0)] = 0
        if not (seeds > 0).any():
            s.lab = np.zeros((s.H, s.W), np.int32)
        else:
            # flood at half size first, then only a band around the borders at full size
            h2, m2 = cv2.dilate(ht, np.ones((2, 2), np.uint8))[::2, ::2], fig[::2, ::2]
            L0 = watershed(h2, seeds[::2, ::2], mask=m2)
            L1 = np.repeat(np.repeat(L0, 2, 0), 2, 1)[:s.H, :s.W]
            f = L1.astype(np.float32)
            e = (cv2.dilate(f, disc(5)) != -cv2.dilate(-f, disc(5)))
            s.lab = watershed(ht, np.where(e, seeds, np.where(fig, L1, 0)), mask=fig)
        s.lab[s.lab == OTHER] = 0
        if s.v:
            un = fig & (s.lab == 0)
            print(f'{s.view or "neutral"}: {len(s.spec)} parts with cut data; {100 * un.sum() / max(fig.sum(), 1):.2f}% of the figure belongs to no stroke')
        s._outer()
        s._claim()
        s._tidy(lab)
        s._features(lab)
        return s.lab

    def _outer(s, reach=3.6):
        """the outline of the figure belongs to the paint beside it. A flood runs along a line faster than across it, so without this the hood
        would own the outline of the arm below it"""
        k, L = s.k, s.lab
        out = np.pad(s.a[..., 3] < .5, 1, constant_values=False)[1:-1, 1:-1]
        w = s.a[..., 3:]                                            # on white: the paint below transparent areas is dark; bold outlines are wide
        dark = (line_strength(s.a[..., :3] * w + 1 - w, k, 5.5) > .2) & (L > 0)
        o = cv2.distanceTransform((~out).astype(np.uint8), cv2.DIST_L2, 5) / k
        rim = (L > 0) & (o <= reach) & (dark | (o < 1.3))
        fill = (L > 0) & ~dark & (o > 1.3)
        if not rim.any() or not fill.any():
            return
        d, i = nd.distance_transform_edt(~fill, return_indices=True)
        near = L[i[0], i[1]]
        hair = np.isin(near, [s.rank[n] + 1 for n in s.names if s.oc[n]['role'] in HAIR])
        take = rim & (d <= (reach + .6) * k) & ~(hair & (d > 2 * k))   # thin points of a lock are line only: they stay with their stroke
        s.lab = np.where(take, near, L)

    def _claim(s, width=1.5):
        """lines between two parts go to the part in front"""
        k = s.k
        lab, dark = s.lab.copy(), (s.line > .25) & (s.lab > 0)
        g = lab.astype(np.float32)
        for i in range(int(round(width * k))):
            g = np.where(dark, np.maximum(g, cv2.dilate(g, np.ones((3, 3), np.uint8) if i % 2 else disc(1))), g)
        new = g.astype(np.int32)
        ch = new != lab
        for i in np.unique(new[ch]):                               # only full pieces of a line are taken over, no spurs into other lines
            m = (new == i).astype(np.uint8)
            y, x = np.nonzero(m)
            b = slice(max(0, y.min() - 8), y.max() + 9), slice(max(0, x.min() - 8), x.max() + 9)
            o = cv2.morphologyEx(m[b], cv2.MORPH_OPEN, disc(max(2, int(.5 * k))))
            new[b] = np.where((m[b] > 0) & ch[b] & (o == 0), lab[b], new[b])
        s.lab = new

    def _tidy(s, lab):
        """locks get clean borders: the light rim that a drawing often has beside dark hair goes to the skin behind it, and the border
        between two locks loses its small waves"""
        k, L, light = s.k, s.lab, lab[..., 0]
        role = [None] + [s.oc[n]['role'] for n in s.names] + [None]
        hair = np.isin(L, [i for i, r in enumerate(role) if r in HAIR])
        skin = np.isin(L, [i for i, r in enumerate(role) if r in ('face', 'neck', 'torso', 'choker', 'white')])
        if not hair.any():
            return
        far = lambda m: cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) / k
        dh, ds = far(hair), far(skin)
        zone = hair & (ds < 2.4)
        if zone.any():
            def mean(m, more):
                w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3 * k)
                return (cv2.GaussianBlur(lab * m[..., None].astype(np.float32), (0, 0), 3 * k) + .03 * np.median(lab[more], 0)) / (w + .03)[..., None]
            H, S = mean(hair & (ds > 1.6) & (s.line < .2), hair & (s.line < .2)), mean(skin & (dh > 1.6) & (s.line < .2), skin & (s.line < .2))
            flip = zone & (S[..., 0] > H[..., 0] + 12) & (np.linalg.norm(lab - S, axis=-1) < np.linalg.norm(lab - H, axis=-1))
            if flip.any():
                L = np.where(flip, nearest(L, skin), L)
                hair &= ~flip
        i = [q for q in np.unique(L[hair]) if q]
        best, who = np.zeros(L.shape, np.float32), L.copy()
        for q in i:
            m = (L == q)
            y, x = np.nonzero(m)
            b = slice(max(0, y.min() - 2 * k), y.max() + 2 * k + 1), slice(max(0, x.min() - 2 * k), x.max() + 2 * k + 1)
            g = cv2.GaussianBlur(m[b].astype(np.float32), (0, 0), .45 * k)
            up = g > best[b]
            best[b] = np.where(up, g, best[b])
            who[b] = np.where(up, q, who[b])
        inner = cv2.erode(hair.astype(np.uint8), disc(k)) > 0      # only between two locks, never at the edge to something else
        s.lab = np.where(inner, who, L)

    def _features(s, lab):
        """areas given as poly, band, pick or ellipse, back to front"""
        s.soft, s.base = {}, s.lab                                  # base: owner without the features; it is completed below every feature
        s.lifted = [s.rank[n] + 1 for n, c in s.spec.items() if c.get('lift')]
        for n, c in s.spec.items():
            if not any(c.get(q) for q in ('poly', 'band', 'ellipse', 'exact')):
                continue
            i, m = s.rank[n] + 1, s.region(c)
            if c.get('pick'):
                q = cv2.cvtColor(color(c['pick'][0], s.oc).reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0]
                d = np.sqrt(((lab - q) ** 2).sum(-1))
                hit = cv2.morphologyEx(((d < c['pick'][1]) & (m > .5)).astype(np.uint8), cv2.MORPH_OPEN, disc(1))
                m = np.minimum(m, cv2.GaussianBlur(grow(hit, .7 * s.k).astype(np.float32), (0, 0), .8))
            free = (s.lab < i) & ((s.lab > 0) | (c.get('pick') is None))
            if c.get('on'):
                on = c['on']
                ok = [s.rank[q] + 1 for q in s.oc.parts if (on == 'hair' and s.oc[q]['role'] in HAIR) or (on != 'hair' and (q in on or base(q) in on))]
                free = np.isin(s.lab, ok)
            s.soft[n] = m * free
            s.lab = np.where((m > .5) & free, i, s.lab)

    # ---- 2. one part: seen area + completed area
    def part(s, n):
        k, i, c, oc = s.k, s.rank[n] + 1, s.spec[n], s.oc
        if c.get('trace'):
            from .side import trace
            return trace(s, n, c)
        role = oc[n]['role']
        lab, su = s.lab, None
        shape = c.get('shape')
        if shape == 'face':
            from .face import face_shape
            shape = face_shape(s, n)
        reach = float(c.get('reach', (13 if role in STRAND else 18) * oc.unit / 100))
        pts = [np.asarray(l, float)[:, :2] for q in ('stroke', 'start', 'end', 'poly', 'band', 'exact') for l in many(c.get(q))] + [np.asarray(l, float)[:, :2] for l in many(shape)]
        pts += [np.asarray(d['curve'], float)[:, :2] for d in (c['draw'] if isinstance(c.get('draw'), list) else [c['draw']] if c.get('draw') else [])]
        if c.get('ellipse'):
            e = c['ellipse']
            pts.append(np.array([[e[0] - e[2], e[1] - e[3]], [e[0] + e[2], e[1] + e[3]]]))
        y, x = np.nonzero(lab == i)
        q = np.concatenate(pts + ([np.stack([[x.min(), y.min()], [x.max(), y.max()]]) / k + s.o] if len(x) else []))
        m = 4 if shape or c.get('draw') or c.get('lift') else max(reach + 4, 40 if role in STRAND else 0)
        lo, hi = np.maximum(np.floor(q.min(0) - m) - s.o, 0).astype(int), np.minimum(np.ceil(q.max(0) + m) - s.o, [s.W // k, s.H // k]).astype(int)
        b = slice(lo[1] * k, hi[1] * k), slice(lo[0] * k, hi[0] * k)
        off = (lo + s.o).astype(float)
        L, rgb, al, line = lab[b], s.a[b][..., :3], s.a[b][..., 3], s.line[b]
        if c.get('draw'):
            o = np.zeros(L.shape + (4,), np.float32)
            for d in (c['draw'] if isinstance(c['draw'], list) else [c['draw']]):
                a = brush([d['curve']], L.shape, k, off) * d.get('alpha', 1.)
                o[..., :3] = np.where(a[..., None] > o[..., 3:], color(d['color'], oc), o[..., :3])
                o[..., 3] = np.maximum(o[..., 3], a)
            return s._done(n, o, off, c)
        if c.get('exact'):
            return s._done(n, s._exact(n, b, off), off, c)
        if c.get('lift'):
            return s._done(n, s._lift(n, b, off), off, c)
        seen = L == i
        q, w = nd.label(seen)                                       # crumbs of a few pixels go
        if w > 1:
            z = nd.sum(seen, q, range(1, w + 1))
            seen = np.array([False] + [v > max(40, .002 * z.max()) for v in z])[q]
        cover = L > i
        if role in ('neck', 'torso', 'arm') and seen.sum() > 400:   # crumbs of another hue at the edge of skin belong to a neighbour (hair beside a neck)
            q = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            t = np.median(q[seen], 0)
            z = seen & (np.hypot(q[..., 1] - t[1], q[..., 2] - t[2]) > 34) & (q[..., 0] > 24) & grow(~seen, 4 * k)
            z = cv2.morphologyEx(z.astype(np.uint8), cv2.MORPH_OPEN, disc(1)) > 0
            seen = seen & ~grow(z, .5 * k)
        off_ = np.zeros_like(seen)
        if s.above is not None and c.get('clip'):                   # only this much of the layer
            q = raster(many(c['clip']), L.shape, k, False, off) > .5
            seen, off_ = seen & q, seen & ~q
        if role in STRAND and seen.any():                           # thin spurs along lines of a neighbour go; the end of the lock stays
            q = cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_OPEN, disc(max(2, int(.8 * k)))) > 0
            q = grow(q, .8 * k) & seen
            for l in lock_line(c):
                e = (np.asarray(l[-1], float)[:2] - off) * k
                y, x = np.ogrid[:seen.shape[0], :seen.shape[1]]
                q |= seen & ((x - e[0]) ** 2 + (y - e[1]) ** 2 < (9 * k) ** 2)
            seen = q
        T = None
        if c.get('twin') and role in STRAND and seen.any() and not shape and c.get('fill') != 'smooth':
            from .finish import carried
            T = carried(oc, c, off, L.shape, k, seen, cover, grow)
        if T is not None:
            q, w = nd.label(seen)                                   # crumbs far away from it belong to nobody; everything else seen is the lock
            if w > 1:
                near_ = nd.maximum(grow(T[..., 3] > .5, 3 * k), q, np.arange(w + 1))
                z = nd.sum(seen, q, np.arange(w + 1))
                seen = seen & ((near_ > 0) | (z > .15 * z.max()))[q]
            full = grow(grow((T[..., 3] > .5) | grow(grow(seen, -k), k), 2 * k), -2 * k)
            su = strand_coords(lock_line(c), *seen.shape, k, off)
            lock, dist, way, across = drawn_lock(full, su, k)
            seen, hid = s._whole(seen, L, i, cover, al, lock, su, k, True)
        elif shape and s.above is not None:                           # a layer without anything on it: the shape only goes on above its upper edge
            y = np.where(seen.any(0), seen.argmax(0), 0)
            hid = (raster(many(shape), L.shape, k, c.get('sharp', False), off) > .5) & ~seen & (np.arange(len(seen))[:, None] < y + 2)
        elif shape:
            full = raster(joined(shape, seen, cover, al, k, off, c.get('sharp', False)) if role not in STRAND and not c.get('from') else many(shape), L.shape, k, c.get('sharp', False), off) > .5
            if role in STRAND and c.get('stroke') and c.get('fill') != 'smooth' and not c.get('from'):
                su = strand_coords(lock_line(c), *seen.shape, k, off)
                lock, dist, way, across = drawn_lock(full, su, k)
                seen, hid = s._whole(seen, L, i, cover, al, lock, su, k, True)
            else:
                hid = full & (cover if not c.get('from') else True) & ~seen
                q, w = nd.label(seen | hid)                         # a sliver of the outline that reaches below something else is no part of it
                if w > 1 and seen.any():
                    z, touch = nd.sum(hid, q, np.arange(w + 1)), np.isin(np.arange(w + 1), np.unique(q[seen]))
                    hid &= (touch | (z > .02 * z.max()))[q]
        elif role == 'face' and s.above is not None:                # whole outline known; goes on below brow, lash and eye
            seen = seen & s.skin[b]
            hid = s.skin[b] & ~seen
        elif c.get('ellipse'):
            hid = (s.region({'ellipse': c['ellipse']}, b, off) > .5) & ~seen
        elif c.get('band'):
            hid = (brush(many(c['band']), L.shape, k, off) > .5) & cover & ~seen
        else:
            hid = cover & (cv2.distanceTransform((~seen).astype(np.uint8), cv2.DIST_L2, 5) <= reach * k) & ~seen
            if role in STRAND and c.get('stroke') and c.get('fill') != 'smooth' and reach > 0:
                su = strand_coords(lock_line(c), *seen.shape, k, off)
                lock, dist, way, across = lock_shape(seen & ~((line > .25) & grow(cover, 2 * k)), cover, su, k, reach, float(c.get('top', reach)))
                seen, hid = s._whole(seen, L, i, cover, al, lock, su, k)
            q, w = nd.label(hid | seen)
            hid &= np.isin(q, np.unique(q[seen]))
            if role not in STRAND and hid.any() and (al < .5).any() and reach > 6:      # as far as the way goes over the figure: not across the gap between two legs
                f, r = max(1, k // 2), int(math.ceil(1.5 * reach * k / max(1, k // 2)))
                z = lambda m: cv2.resize(m.astype(np.uint8), (m.shape[1] // f + 1, m.shape[0] // f + 1), interpolation=cv2.INTER_NEAREST)
                way, go, e = z(seen), z(al > .5), np.ones((3, 3), np.uint8)
                for j in range(r):
                    way = np.minimum(cv2.dilate(way, e if j % 2 else disc(1)), np.maximum(go, way))
                hid &= cv2.dilate(cv2.resize(way, (hid.shape[1], hid.shape[0]), interpolation=cv2.INTER_NEAREST), np.ones((2 * f + 1, 2 * f + 1), np.uint8)) > 0
        own = (s.base[b] == i) & np.isin(L, s.lifted) & ~seen         # a feature moves on its own: what it was drawn on is always there
        if su is not None:                                          # but no spurs that the flood sent along the line of the feature
            own = own & (lock if lock.any() else strand_width(seen, own, *su[:3], k))
        if role == 'face' and s.above is not None:
            own = own & s.skin[b]
        if c.get('ellipse') and own.any():                          # an iris stays inside its ellipse, whatever the flood gave to it below the lashes
            e = c['ellipse']
            own = own & (s.region({'ellipse': [e[0], e[1], e[2] + .3, e[3] + .3]}, b, off) > .5)
        hid |= own
        if c.get('within'):
            hid = hid & (s.figure[b] > .5)
            seen = seen & (s.figure[b] > .5)
        if shape:                                                   # a crumb of something else inside a given outline is no hole
            hid |= nd.binary_fill_holes(seen | hid) & ~seen & (al > .5)
        # colours that may be continued: seen, away from the border to the covering part, not its line
        skin = role in ('face', 'white', 'iris', 'neck')
        edge = max(2, int((1.8 if skin else .8) * k))
        out_ = al < .5 if s.above is None else np.zeros_like(cover)  # a layer keeps its own outline
        near = grow(cover | out_, edge) if role != 'iris' else grow(cover | out_, int(1.2 * k))
        if role in ('face', 'neck'):                                # dark crumbs inside the skin (tips of locks) are not skin; the outline is
            q, w = nd.label((line > .2) & seen)
            if w:
                rim_ = np.zeros(w + 1, bool)
                rim_[np.unique(q[grow((L < i) & ~cover, 2.5 * k)])] = True
                near |= grow((q > 0) & ~rim_[q], 1.2 * k) & seen
        good = seen & ~near
        if role in STRAND:                                          # a line at the end or at the edge of a strand is not continued
            good &= ~((line > .22) & (grow(cover, 2.6 * k) | grow(~seen, 2.4 * k)))
            if good.any():                                          # nor the light halo that a drawing has where the background shows between two locks
                q = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
                r = np.hypot(q[..., 1], q[..., 2])
                good &= ~((q[..., 0] > np.median(q[good][:, 0]) + 12) & (r < .6 * np.median(r[good])))
        flat = np.ones_like(seen) if c.get('lines') else line < .22    # "lines": drawn lines inside the part are part of its paint
        if role not in STRAND or c.get('fill') == 'smooth':
            good &= flat
        if c.get('avoid') is not None:
            good &= ~(c['avoid'][b])
        if c.get('from'):
            ids = [s.rank[q] + 1 for q in oc.parts if q in c['from'] or base(q) in c['from']]
            good = np.isin(L, ids) & ~grow(~np.isin(L, ids), edge) & (line < .3)
        if good.sum() < 30:
            good = grow(seen, -2)
        if good.sum() < 10:
            good = seen
        if su is not None:
            z = seen & ~grow(lock, 2 * k)                           # paint that does not belong to the lock its stroke describes
            if z.sum() > max(.06 * seen.sum(), 12 * k * k):
                y, x = np.nonzero(z)
                j = np.argmin((y - np.median(y)) ** 2 + (x - np.median(x)) ** 2)
                s.loose[n] = (float(z.sum() / seen.sum()), x[j] / k + off[0], y[j] / k + off[1])
        want = hid | (seen & near & (grow(cover, edge) | skin))
        out, redone = rgb.copy(), None
        if want.any() and good.any():
            how = c.get('fill', 'strand' if role in STRAND else 'smooth')
            st = many(c.get('guide')) or lock_line(c) or many(c.get('band'))
            if c.get('ellipse'):
                f = radial_fill(rgb, good, want, c['ellipse'], k, off)
            elif how == 'strand' and st:
                f = strand_fill(rgb, good, want, st, k, off, su)
            else:
                f = push_pull(rgb, good)
            if su is not None and c.get('tone'):
                tab = s._tone(c['tone'][0])
                if tab is not None:
                    f = np.where(lock[..., None], lay(tab, way, across) * float(c['tone'][1] if len(c['tone']) > 1 else 1.), f)
            if own.any() and su is None and (good & (line < .22)).any():
                f = np.where(own[..., None], push_pull(rgb, good & (line < .22) & ~grow(own, .5 * k)), f)
            if c.get('from'):
                f = f * float(c.get('shade', 1.))
            if role == 'face' and s.above is not None and c.get('repaint') is not None:
                f = c['repaint'][0][b]                              # plain skin, the same that the shadow layer was measured against
            keep = seen & (flat if not skin else ~near) & ~hid              # the rim beside a covering part keeps its paint unless it holds that part's line
            if su is not None:
                keep &= ~(grow(cover, 2.2 * k) & ((rgb - f).sum(-1) < -.10))
                want = want | (seen & ~keep & grow(cover, 2.2 * k))
            elif not c.get('lines'):                                # a hair-thin rest of the neighbour's line would show as a seam once the neighbour moves
                z = seen & grow(cover, .8 * k) & ((rgb - f).sum(-1) < -.06)
                keep &= ~z
                want = want | z
            redone = seen & want & ~keep
            w_ = cv2.GaussianBlur((want & ~keep).astype(np.float32), (0, 0), .25 * k)[..., None] * (want | seen)[..., None]
            out = np.where(hid[..., None], f, rgb * (1 - w_) + f * w_)
        if c.get('repaint') is not None:                            # shadows taken off the skin
            w_ = c['repaint'][1][b][..., None]
            out = np.where(seen[..., None], out * (1 - w_) + c['repaint'][0][b] * w_, out)
        if role == 'face' and s.above is not None and c.get('repaint') is not None:       # its outline goes on where a lash wing crosses it
            d = cv2.distanceTransform(s.skin[b].astype(np.uint8), cv2.DIST_L2, 5) / k
            dark = seen & (d < 2.4) & (out.sum(-1) < 1.1)
            gap = s.skin[b] & (d < 2.4) & grow(hid | (L != i), 1.5 * k) & ~dark & (cv2.distanceTransform((~dark).astype(np.uint8), cv2.DIST_L2, 5) < 9 * k)
            if dark.sum() > 20 * k and gap.any():
                w_ = np.clip((1.6 - d) * k / 1.5 + .5, 0, 1) * np.clip(2 * cv2.GaussianBlur(grow(gap, 1.5 * k).astype(np.float32), (0, 0), .6 * k), 0, 1)
                w_ = w_[..., None]
                out = out * (1 - w_) + np.median(out[dark], 0) * w_
        if su is not None and c.get('ink', True):                   # hidden edges get the line that the drawn edges have
            w, z = float(oc.c.get('line', 1.5)), seen & (line > .35)
            col = np.median(rgb[z], 0) if z.sum() > 6 * k * k else color('ink', oc)
            way = (su[2] + np.vectorize(su[4].get)(su[3])) / k if len(su[4]) > 1 else (su[2] + su[4][0]) / k
            ink = np.clip((w - dist) * k / 1.5 + .5, 0, 1) * np.clip((way - 10) / 14, 0, 1) * (hid & lock & ~own)
            out = out * (1 - ink[..., None]) + col * ink[..., None]
        M = seen | hid
        a = s._edge(M, al if s.above is None else np.where(hid, 1, al), cover)
        if su is not None:                                          # paint of a neighbouring lock that closes a notch: as in the picture
            z = hid & ~cover & (L != i) & (al > .5) & np.isin(L, s.hair)
            out = np.where(z[..., None], rgb, out)
            hid = hid & ~z
        if c.get('outline') and (hid.any() or off_.any() or c.get('within')):
            e = cv2.distanceTransform(np.pad(M.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            old = hid if not c.get('within') else hid | (seen & grow(s.figure[b] < .5, c['outline'][1] * k + 1))
            if redone is not None:                                  # where the end of the drawn outline was taken for the neighbour's line
                old = old | (redone & grow(al < .5, c['outline'][1] * k + 1))
            old = old | (seen & grow(off_, c['outline'][1] * k + 1))
            ink = np.clip((c['outline'][1] * k - e) / 1.5 + .5, 0, 1) * (cv2.GaussianBlur(old.astype(np.float32), (0, 0), 1.2) > .5)
            for q in c['outline'][2] if len(c['outline']) > 2 else []:                # boxes without a line
                x0, y0, x1, y1 = [int(round(v * k)) for v in (q[0] - off[0], q[1] - off[1], q[2] - off[0], q[3] - off[1])]
                ink[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 0
            out = out * (1 - ink[..., None]) + color(c['outline'][0], oc) * ink[..., None]
        e = grow(M, -max(1, int(.3 * k)))                           # colour of the outermost texels from inside: no neighbour shines through
        if e.any():
            out = np.where(e[..., None], out, nearest(out, e))
        F = None
        if c.get('finished', True):                                 # a finished picture of this lock or item came back (intake.py)
            from .finish import finished, blend
            F = finished(oc, n, off, L.shape, k) if T is None else T
            if F is not None:
                out, a, hid = blend(oc, n, F, out, a, M & ~hid, hid, cover, al, k, grow, .78 if T is None else .5, keep=T is not None)
        if reach > 0 and not c.get('ellipse'):                      # (an iris ends at its ellipse) two parts that meet with soft edges let the ground shine through: the one behind goes on a little
            lap = grow(seen, 1.6 * k) & cover & (a < .98)
            if lap.any():
                z = grow(seen, 1.6 * k) & (cover | seen)
                z = np.minimum(np.clip(cv2.GaussianBlur(z.astype(np.float32), (0, 0), .22 * k) * 2 - .5, 0, 1), z)
                out = np.where((lap & (a < .5))[..., None], nearest(out, a > .9), out)
                a = np.where(lap, np.maximum(a, z), a)
                hid = hid | (lap & ~seen & (a > .5))
        if su is not None and c.get('flow', oc.c.get('flow', True)) and len(su[4]) == 1:       # one smooth shape from root to tip
            from .flow import flow
            note = {}
            out, a, hid = flow(out, a, M & ~hid, hid, cover, su, k, color('ink', oc), float(oc.c.get('line', 1.5)), c.get('wave'), note=note)
            if s.v:
                print('flow', n, note)
        return s._done(n, np.dstack([out, a, hid]), off, c, seen=round(float(seen.sum()) / max(float(M.sum()), 1), 3), finished=True if F is not None else None)

    def _tone(s, n):
        """paint table of the visible area of a lock"""
        k, m, c = s.k, s.lab == s.rank[n] + 1, s.spec.get(n)
        if c is None or not m.any() or not c.get('stroke'):
            return None
        y, x = np.nonzero(m)
        b = slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1)
        m, line = m[b], s.line[b]
        q, u, _, num, ln = strand_coords(lock_line(c), *m.shape, k, s.o + np.array([b[1].start, b[0].start]) / k)
        m &= num == 0
        w = np.clip((q - 60 * k) / max(ln[0], 1), 0, 1)
        i = np.clip((w * 60).astype(int), 0, 60)
        lo, hi = nd.minimum(u[m], i[m], np.arange(61)), nd.maximum(u[m], i[m], np.arange(61))
        good = m & (line < .2) & (grow(~m, 1.5 * k) == 0)
        return swatch(s.a[b][..., :3], good, w, np.clip(2 * (u - lo[i]) / np.maximum(hi[i] - lo[i], 1) - 1, -1, 1)) if good.sum() > 50 else None

    def _whole(s, seen, L, i, cover, al, lock, su, k, drawn=False):
        """a lock is one complete smooth shape: small frays that stick out of it go where another part lies behind them (that part goes on
        below), small notches are closed with the paint the picture has there. Its edge against the background and its point stay as drawn.
        -> seen, hidden"""
        hair = np.isin(L, s.hair)
        tip = (su[2] > -7 * k) & ~grow(cover, 2 * k)                # a point that something covers follows the predicted shape
        out = seen & ~grow(lock, .35 * k) & ~(tip & (not drawn))
        q, w = nd.label(out & grow(((L > 0) & (L < i)) | cover, 3 * k))
        if w:
            z = nd.sum(q > 0, q, np.arange(w + 1))
            d = nd.maximum(cv2.distanceTransform(out.astype(np.uint8), cv2.DIST_L2, 5), q, np.arange(w + 1))
            ok = (z < 60 * k * k) & (d < 3 * k)
            ok[0] = False
            seen = seen & ~ok[q]
        mine = cover | (L == i) | (hair & grow(seen, 2.5 * k))
        q, w = nd.label(lock & ~mine & (al > .5))                   # slits and chips inside the shape are no gaps
        if w:
            d = nd.maximum(cv2.distanceTransform((lock & ~mine).astype(np.uint8), cv2.DIST_L2, 5), q, np.arange(w + 1))
            ok = d < 1.3 * k
            ok[0] = False
            mine |= ok[q]
        M = seen | (lock & mine)
        keep = (grow(al < .5, 1.3 * k) | tip) & ~grow(cover, 2 * k)  # drawn against the background: exact
        g = cv2.GaussianBlur(M.astype(np.float32), (0, 0), .55 * k) > .5
        g = np.where(keep, M, g & (M | mine))
        return seen & g, g & ~seen

    def _edge(s, M, al, cover):
        """soft edge: the picture's own edge against the background, a clean cut elsewhere"""
        a = np.clip(cv2.GaussianBlur(M.astype(np.float32), (0, 0), .22 * s.k) * 2 - .5, 0, 1)
        rim = (al < .999) & ~grow(cover, 2)
        g = grow(M, max(1, s.k // 2))
        return np.where(rim & g, np.minimum(al, cv2.GaussianBlur(g.astype(np.float32), (0, 0), .2 * s.k)), a)

    def _exact(s, n, b, off):
        """a small feature with a given outline"""
        k, c, i, rgb = s.k, s.spec[n], s.rank[n] + 1, s.a[b][..., :3]
        m = exact_mask(c['exact'], rgb.shape[:2], k, off)
        front = s.lab[b] > i
        rim = grow(front, 1.1 * k) | ((s.line[b] > .25) & grow(np.isin(s.lab[b], s.hair) & front, 2.4 * k))
        if c.get('color'):
            return np.dstack([np.broadcast_to(color(c['color'], s.oc), rgb.shape), m * float(c.get('alpha', 1.))]).astype(np.float32)
        d = cv2.distanceTransform((m > .5).astype(np.uint8), cv2.DIST_L2, 5)
        if c.get('core'):                                           # soft edges and thin places take the colour of the line itself
            rgb = cv2.erode(rgb, disc(max(1, int(round(.4 * k)))))
            good = (m > .9) & ~rim
        else:
            good = (m > .98) & (d > .45 * k) & ~rim
        if good.sum() < 20:
            good = (m > .5) & ~front if ((m > .5) & ~front).any() else m > .5
        if c.get('profile'):
            f = np.zeros_like(rgb)
            for l in many(c['exact']):
                q = pointed(l)
                g = np.linalg.norm(q[:, None] - q[None], axis=-1)   # the two ends: the points that lie farthest apart
                i0, i1 = sorted(np.unravel_index(g.argmax(), g.shape))
                D = []
                for e in (q[i0:i1 + 1], np.concatenate([q[i1:], q[:i0 + 1]])):
                    z = np.full(m.shape, 255, np.uint8)
                    cv2.polylines(z, [np.round((e - off) * k * 8).astype(np.int32)], False, 0, 1, cv2.LINE_8, 3)
                    D.append(cv2.distanceTransform(z, cv2.DIST_L2, 5))
                v = (D[0] - D[1]) / np.maximum(D[0] + D[1], 1e-3)
                h = np.clip(((v + 1) * 8).astype(int), 0, 15)
                own = m > .5
                t = np.array([np.median(rgb[good & (h == j)], 0) if (good & (h == j)).sum() > 6 else [np.nan] * 3 for j in range(16)])
                ok = ~np.isnan(t[:, 0])
                if not ok.any():
                    continue
                t = np.stack([np.interp(np.arange(16), np.nonzero(ok)[0], t[ok, j]) for j in range(3)], 1)
                t = np.stack([np.convolve(np.pad(t[:, j], 1, mode='edge'), [.25, .5, .25], 'valid') for j in range(3)], 1)
                w = np.stack([np.interp(v, (np.arange(16) + .5) / 8 - 1, t[:, j]) for j in range(3)], -1)
                f = np.where(own[..., None] | (f.sum(-1, keepdims=True) == 0), w, f)
            w = np.clip(cv2.distanceTransform((good | ((m > .02) & ~rim & (m < .99))).astype(np.uint8), cv2.DIST_L2, 5) / (1.6 * k), 0, 1) * good
            w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), .4 * k)[..., None] * (m > .5)[..., None]
            out = rgb * w + f * (1 - w)
            return np.dstack([out.clip(0, 1), m]).astype(np.float32)
        f = push_pull(rgb, good)
        return np.dstack([np.where(good[..., None], rgb, f), m]).astype(np.float32)

    def _lift(s, n, b, off):
        """a feature painted on the parts behind it; it goes on below what covers it"""
        from .parts import paste
        k, m, c, i = s.k, s.soft[n][b], s.spec[n], s.rank[n] + 1
        h, w = m.shape
        behind = [q for q in s.names[:s.rank[n]] if q in s.done and rest_opacity(s.oc, q, s.turn) > .02]
        P = paste(s.oc, s.done, (off[0], off[1], off[0] + w / k, off[1] + h / k), k, behind)
        bg = P[..., :3] * P[..., 3:] + s.a[b][..., :3] * (1 - P[..., 3:])
        col, sg = c.get('color'), {'dark': -1, 'light': 1}.get(c.get('sign'), 0)
        o = unblend(s.a[b][..., :3], bg, m, c.get('floor', .05), col=None if col is None else color(col, s.oc), sign=sg)
        front = s.lab[b] > i
        full = s.region({q: c[q] for q in ('poly', 'band', 'ellipse', 'clip', 'sharp') if c.get(q)}, b, off)
        hid = front & (full > .02)
        if c.get('band'):
            su = strand_coords(many(c['band']), h, w, k, off)
            if c.get('on'):                                         # lines of a feature on hair: only what runs along it
                o[..., 3] = islands(along(o[..., 3], m > .02, su, k), .01, 12)
        elif c.get('sign') and not c.get('pick'):
            o[..., 3] = islands(o[..., 3])
            q, w = nd.label(nd.binary_fill_holes(o[..., 3] > .5) & (o[..., 3] <= .5))         # pin holes, not real gaps
            if w:
                z = nd.sum(q > 0, q, np.arange(w + 1)) < 5 * k * k
                z[0] = False
                hole = grow(z[q], 1)
                o = np.where(hole[..., None], np.dstack([nearest(o[..., :3], (o[..., 3] > .9) & ~hole), np.maximum(o[..., 3], z[q])]), o)
        if c.get('on') or not hid.any() or c.get('hidden') is False:
            return o
        hair = np.isin(s.lab[b], [s.rank[q] + 1 for q in s.oc.parts if s.oc[q]['role'] in HAIR]) & front
        rim = grow(front, 1.1 * k) | ((s.line[b] > .25) & grow(hair, 3 * k))       # edge pixels of the covering part do not count as paint
        known = (m > .5) & ~rim
        if known.sum() < 40:
            return o
        want = (hid | (rim & (m > .02))) & ~known
        if not c.get('band'):
            want &= grow(known, float(c.get('reach', 5)) * k)
        q = np.dstack([o[..., :3] * o[..., 3:], o[..., 3:]])
        if c.get('band'):
            q = strand_fill(q, known | ((m <= .02) & ~front & ~rim & grow(m > .02, 3)), want, None, k, off, su)
        else:
            c_ = known & (o[..., 3] > .5 * np.quantile(o[..., 3][known], .9))
            solid = c_.sum() > .6 * known.sum()                     # a feature that fills its area: the given area is the outline of the hidden part
            q = np.where(want[..., None], push_pull(q, c_ if solid else known | ((m <= .02) & ~front & ~rim)), q)
        r = np.where(want, np.minimum(q[..., 3], full), o[..., 3] * ~(rim & ~want))
        rgb = np.where(want[..., None], q[..., :3] / np.maximum(q[..., 3:], 1e-3), o[..., :3])
        solid = r > .5
        return np.dstack([np.where((r > .1)[..., None], rgb, nearest(rgb, solid) if solid.any() else rgb), r])

    def _done(s, n, img, off, c, **more):
        from .parts import crop
        if c.get('even'):                                           # {"size": 5, "share": .8, "tone": [r, g, b] 0..1}: soft gradients instead of flat bands
            from .side import even
            img = even(img, s.k, **c['even'])
        p = crop(img, off[0], off[1], s.k)
        if p is None:
            print('empty part:', n)
            return None
        if p['img'].shape[2] > 4:                                   # where the paint was predicted, not seen
            p['img'], p['hid'] = p['img'][..., :4], p['img'][..., 4]
        st = lock_line(c)
        if st and s.oc[n]['role'] in STRAND + ('animalear',):
            p['root'], p['tip'] = np.asarray(st[0][0], float)[:2], np.asarray(st[0][-1], float)[:2]
        for q in ('root', 'tip', 'soft', 'breath'):
            if c.get(q) is not None:
                p[q] = c[q]
        p.update(more)
        return p

    # ---- 3. shadow of the hair on the face
    def shadow(s, n, face):
        """soft shadow beside the hair becomes a layer of its own; the skin below it is freed of it (before the face is cut)"""
        k, F = s.k, s.lab == s.rank[face] + 1
        if not F.any():
            return None
        ids = [s.rank[q] + 1 for q in s.oc.parts if s.oc[q]['role'] in HAIR and s.rank[q] > s.rank[face]]
        H = np.isin(s.lab, ids) if s.above is None else s.above
        y, x = np.nonzero(F)
        m = int(16 * k)
        b = slice(max(0, y.min() - m), y.max() + m), slice(max(0, x.min() - m), x.max() + m)
        F, H, rgb, line, L = F[b], H[b], s.a[b][..., :3], s.line[b], s.lab[b]
        r = float(s.spec[n].get('width', 11))
        dh = cv2.distanceTransform((~H).astype(np.uint8), cv2.DIST_L2, 5) / k
        feat = (L > s.rank[face] + 1) & (~H if s.above is None else True)
        if s.above is None:
            feat = grow(feat, 2 * k)
        elif getattr(s, 'orig', None) is not None:                  # the model blurs around features, the original does not
            feat = grow(feat, 1.3 * k) | (grow(feat, 3 * k) & ~s.orig[b])
        else:
            feat = grow(feat, 3 * k)
        edge = None
        if s.above is not None:                                     # the outline of the face is neither shadow nor skin
            F = s.skin[b]
            q = F & ~H & (line < .1) & ~feat
            q = np.median(rgb[q], 0).sum() if q.any() else 2.4
            edge = (rgb.sum(-1) < q - .5) & (cv2.distanceTransform(F.astype(np.uint8), cv2.DIST_L2, 5) < 2.6 * k)
            edge = grow(edge & (L == s.rank[face] + 1), .5 * k)
            feat |= edge
        clean = F & (dh > r) & (line < .12) & ~feat
        if clean.sum() < 200:
            return None
        B = push_pull(rgb, clean)
        d = np.sqrt(((rgb - B) ** 2).sum(-1)) * ((rgb.sum(-1) < B.sum(-1)))
        zone = F & (dh < r) & (dh > .6 if s.above is None else True) & (line < .3) & ~feat
        if not zone.any():
            return None
        t = max(np.quantile(d[zone], .9), .04)
        S = np.median(rgb[zone & (d > t * .8)], 0)
        v = S - B
        a = ((rgb - B) * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-4)
        ink = grow((a > 1.8) & (dh < 3), .35 * k)                   # remains of the hair outline are neither shadow nor skin
        near = np.clip((r + 2 - dh) / 3, 0, 1)
        a = np.where(ink, 0, np.clip(a, 0, 1)) * near
        a = np.where(F & ~feat, np.clip((a - .12) / .76, 0, 1), 0).astype(np.float32)
        a = cv2.GaussianBlur(cv2.morphologyEx(a, cv2.MORPH_OPEN, disc(2)), (0, 0), .2 * k)
        if s.above is None:
            rim = F & (dh > .5) & (dh < 1.3)                        # goes on below the hair as it is at its edge
            w = np.where(F & (dh > .5), a, nearest(a, rim) if rim.any() else 0).astype(np.float32)
            w = np.where(H | (F & (dh <= .5)), cv2.GaussianBlur(w, (0, 0), k), w)
            far = cv2.distanceTransform((~F).astype(np.uint8), cv2.DIST_L2, 5) / k
            w = w * np.clip((18 - far) / 6, 0, 1) * (H | F)
        else:                                                       # known everywhere; below brow, lash and eye as it is around them
            v = np.clip((push_pull(a[..., None], F & ~feat)[..., 0] - .44) / .12, 0, 1)      # with an edge, as a drawn shadow has it
            v = v * np.clip((8 - cv2.distanceTransform((~(F & ~feat & (a > .5))).astype(np.uint8), cv2.DIST_L2, 5) / k) / 2, 0, 1)      # no further than 8 px
            z = cast(H, a > .5, F & ~H & ~feat & (dh < r + 3), k)
            w = np.where(feat & F, v if z is None else np.where(H, np.maximum(v, z), z), a) * F
            if z is not None:                                       # its edge wavers where the light is weak: a border that lies this near takes the clean line
                q = np.pad((w > .5) != (z > .5), 3 * k).astype(np.uint8)
                q = cv2.morphologyEx(q, cv2.MORPH_OPEN, disc(int(.045 * s.oc.unit * k)))[3 * k:-3 * k, 3 * k:-3 * k] > 0
                w = np.where(grow(q, k) | H, w, cv2.GaussianBlur(z, (0, 0), .25 * k)) * F
            q = np.pad(w > .5, 3 * k)                               # threads, pin holes and crumbs beside the features are remains of them
            q = cv2.morphologyEx(cv2.morphologyEx(q.astype(np.uint8), cv2.MORPH_CLOSE, disc(int(1.4 * k))), cv2.MORPH_OPEN, disc(int(.6 * k)))
            q = islands(1. - islands(q.astype(np.float32), 0, 14 * k * k), 0, 14 * k * k) < .5
            q = cv2.GaussianBlur(q[3 * k:-3 * k, 3 * k:-3 * k].astype(np.float32), (0, 0), .3 * k)
            z = cv2.GaussianBlur((grow(feat & ~edge, 3.5 * k) | grow(H, -k)).astype(np.float32), (0, 0), .5 * k)
            w = (w * (1 - z) + q * z) * F * (1 - cv2.GaussianBlur(edge.astype(np.float32), (0, 0), .2 * k))
        R = np.zeros((s.H, s.W, 3), np.float32), np.zeros((s.H, s.W), np.float32)
        R[0][b], R[1][b] = B, np.where(F & ~feat, np.maximum(np.clip((r - 2 - dh) / 2, 0, 1), np.clip(a * 1.5, 0, 1)), 0)
        if edge is not None:                                        # below the features plain skin
            R[1][b] = cv2.GaussianBlur(np.where(F & feat & ~edge, 1, R[1][b]).astype(np.float32), (0, 0), .4 * k) * F * ~edge
        s.spec[face]['repaint'] = R
        av = np.zeros((s.H, s.W), bool)
        av[b] = a > .03
        s.spec[face]['avoid'] = av
        o = np.dstack([np.broadcast_to(S, rgb.shape), w])
        return s._done(n, o, s.o + np.array([b[1].start, b[0].start]) / k, {})

    def all(s, only=None, done=None, skip=()):
        """every part, back to front (thin features need the finished parts behind them). skip: names that are ready in `done`"""
        if not hasattr(s, 'lab'):
            s.label()
        s.done, s.loose = dict(done or {}), {}
        o = {}
        sh = {c['shadow']: n for n, c in s.spec.items() if c.get('shadow')}
        for n, c in s.spec.items():
            if c.get('mouth') or c.get('drawn') or c.get('shadow') or c.get('under') or n in skip:
                continue
            if n in sh and (not only or any(q in only or base(q) in only for q in (n, sh[n]))):      # else a run over another area would overwrite it
                p = s.shadow(sh[n], n)
                if p is not None:
                    s.done[sh[n]] = o[sh[n]] = p
            if only and n not in only and base(n) not in only:
                continue
            if c.get('slat'):
                from .plain import slat
                p = slat(s, n)
            elif c.get('tuft'):
                from .plain import tuft
                p = tuft(s.oc, c['tuft'], hair_paint(s.oc, s.done), s.k, c.get('strands'))
                p.update({q: c[q] for q in ('root', 'tip') if c.get(q) is not None})
            elif c.get('strip'):
                from .plain import strip
                p = strip(s.oc, s.done.get(c['strip']), s.k)
            elif c.get('repeat'):
                from .plain import repeat
                p = repeat(s, n)
            elif c.get('plain') and (c['plain'] or {}).get('shape') and not c.get('stroke'):      # nothing to cut: made from numbers alone
                from .plain import skin
                p = skin(s.oc, n, None, s.done)
            else:
                p = s.part(n)
                if p is not None and s.oc[n]['role'] in HAIR and not c.get('lift') and not c.get('pick'):      # loose bits of a neighbour's line: seen beside the head at a turn
                    q = p['img'][..., 3]
                    h, w = nd.label(q > .02, np.ones((3, 3)))
                    z = np.bincount(h.ravel(), minlength=w + 1)
                    z = z < min(60 * s.k ** 2, .02 * z[1:].max()) if w else z < 0
                    z[0] = False
                    if z.any():
                        p = {**p, 'img': np.dstack([p['img'][..., :3], np.where(z[h], 0, q)]).astype(np.float32)}
                if p is not None and c.get('plain'):
                    from .plain import skin
                    p = skin(s.oc, n, p, s.done)
            if p is not None and s.oc[n]['role'] in ('leg', 'garment') and not c.get('lift'):      # pin holes below laces, eyelets, zip: the cloth is closed there
                q = p['img'][..., 3]
                h, w = nd.label(nd.binary_fill_holes(q > .5) & (q <= .5))
                z = np.bincount(h.ravel(), minlength=w + 1) < 30 * s.k ** 2
                z[0] = False
                if z.any():
                    z = grow(z[h], .8 * s.k)
                    p = {**p, 'img': np.dstack([np.where(z[..., None], nearest(p['img'][..., :3], (q > .95) & ~z), p['img'][..., :3]), np.maximum(q, z)]).astype(np.float32)}
            if p is not None and c.get('trim'):                     # spurs on a smooth outline: ends of lines that belonged to what lies behind
                q, r = p['img'][..., 3], int(round(float(c['trim']) * s.k))
                m = np.pad((q > .5).astype(np.uint8), r)
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))[r:-r, r:-r]
                e = q.shape[0] - r * 2                              # the cut ends above and below keep their corners
                g = cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.)
                g[:2 * r], g[e:] = 1, 1
                p = {**p, 'img': np.dstack([p['img'][..., :3], np.minimum(q, np.clip(g * 1.6, 0, 1))])}
            if p is not None and c.get('borrow'):
                from .borrow import borrow
                p = borrow(s.oc, n, p, c['borrow'])
            if p is not None and c.get('strands') and not c.get('tuft'):
                from .plain import strands
                X, Y = int(round((p['ox'] - s.o[0]) * s.k)), int(round((p['oy'] - s.o[1]) * s.k))
                b = np.zeros(p['img'].shape[:2], bool)
                src = s.orig if s.above is not None else np.ones((s.H, s.W), bool)
                q = src[max(Y, 0):Y + b.shape[0], max(X, 0):X + b.shape[1]]
                b[max(-Y, 0):max(-Y, 0) + q.shape[0], max(-X, 0):max(-X, 0) + q.shape[1]] = q
                if p.get('hid') is not None:
                    b &= p['hid'] < .5
                look = hair_paint(s.oc, s.done)
                p = strands(p, c['strands'], look, b)
            if p is not None and c.get('melt'):
                from .plain import melt
                l = c['stroke'][0] if np.ndim(c['stroke'][0][0]) else c['stroke']
                p = melt(p, [q[:2] for q in list(c.get('start') or []) + list(l)], float(c['melt']))
            if p is not None and c.get('calm'):                     # {"area": [[x, y], ...], "dark": .9}: a filling with hard borders replaced by a smooth one
                from .side import calm
                i = p['img']
                p = {**p, 'img': np.dstack([calm(i[..., :3], i[..., 3], raster(many(c['calm']['area']), i.shape[:2], s.k, False, np.array([p['ox'], p['oy']])) > .5, s.k, float(c['calm'].get('dark', 1.))), i[..., 3]]).astype(np.float32)}
            if p is not None and c.get('gentle') and (c.get('stroke') or c['gentle'].get('along')):
                from .plain import gentle
                l = c['gentle'].get('along') or (c['stroke'][0] if np.ndim(c['stroke'][0][0]) else c['stroke'])
                p = gentle(s.oc, p, [q[:2] for q in list(c.get('start') or []) + list(l)], c['gentle'], s.done)
            if p is not None and c.get('mend'):
                from .plain import mend
                p = mend(p, c['mend'])
            if p is not None:
                s.done[n] = o[n] = p
        if s.v and s.loose:
            print('paint outside its own lock (give it a stroke or a part of its own; where only its ink runs into the ink of a neighbour, a "barrier" along the border):', '; '.join(f'{n} {100 * a:.0f}% at {x:.0f},{y:.0f}' for n, (a, x, y) in s.loose.items()))
        return o

    def overlay(s, box, k=4., names=True, alpha=.5):
        """label map in colours over the picture, with part names: for checking the strokes"""
        from .picture import grid
        x0, y0, x1, y1 = box
        g = np.random.default_rng(5)
        P = np.concatenate([[[1, 1, 1]], g.uniform(.05, 1, (len(s.oc.parts) + 2, 3))]).astype(np.float32)
        K, X0, Y0 = s.k, int(x0 - s.o[0]), int(y0 - s.o[1])
        b = slice(max(0, Y0 * K), int((y1 - s.o[1]) * K)), slice(max(0, X0 * K), int((x1 - s.o[0]) * K))
        L = s.lab[b]
        o = (s.a[b][..., :3] * s.a[b][..., 3:] + (1 - s.a[b][..., 3:])) * (1 - alpha) + P[L] * alpha
        o[cv2.morphologyEx(L.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0] = (1, 1, 0)
        o[(L == 0) & (s.a[b][..., 3] > .5)] = (1, 0, 0)
        im = grid(np.dstack([o, np.ones(L.shape, np.float32)]), (0, 0, L.shape[1] / K, L.shape[0] / K), k=k, step=0, scale=K)
        if names:
            for i in np.unique(L):
                if i == 0:
                    continue
                m = np.pad((L == i).astype(np.uint8), 1)
                d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
                y, x = np.unravel_index(d.argmax(), d.shape)
                t = s.names[i - 1] if i <= len(s.names) else 'other'
                q = (int(x / K * k) - 3 * len(t), int(y / K * k) + 4)
                cv2.putText(im, t, q, 0, .38, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.putText(im, t, q, 0, .38, (0, 0, 0), 1, cv2.LINE_AA)
        return im


# ---------------------------------------------------------------------------------------------------- everything together
def source(oc, view=None):
    """enlarged picture with free background, kept in work/enlarged"""
    import json, os
    from .picture import imread, imwrite, enlarge, cutout, punch
    src = oc.c['source']
    f = src['neutral'] if view is None else src['views'][view]
    f = {'file': f} if isinstance(f, str) else f
    g = oc.data('enlarged', (view or 'neutral') + '.png')
    key, note = json.dumps([f['file'], f.get('holes')]), oc.data('enlarged', 'made.json')
    made = json.load(open(note, encoding='utf8')) if os.path.exists(note) else {}
    if not os.path.exists(g) or os.path.getmtime(g) < os.path.getmtime(oc.at(f['file'])) or made.get(view or 'neutral', key) != key:
        a = imread(oc.at(f['file']))
        free = a[..., 3].min() < .5
        a = punch(enlarge(a, oc.texels), np.asarray(f.get('holes') or np.zeros((0, 2)), float) * oc.texels) if free else cutout(enlarge(a[..., :3], oc.texels), k=oc.texels, holes=np.asarray(f.get('holes') or np.zeros((0, 2)), float) * oc.texels,
                                                                             above=(oc.marks['chin'] + .15 * oc.unit) / a.shape[0])
        imwrite(g, a)
    if made.get(view or 'neutral') != key:
        made[view or 'neutral'] = key
        with open(note + '.new', 'w', encoding='utf8') as q:       # another run may be reading it
            json.dump(made, q)
        os.replace(note + '.new', note)
    a = imread(g)
    if f.get('flip'):
        a = a[:, ::-1]
    if f.get('shift'):                                             # canonical px, to bring the axis of the view onto the axis
        a = np.roll(a, (int(round(f['shift'][1] * oc.texels)), int(round(f['shift'][0] * oc.texels))), (0, 1))
    return a


def cutter(oc, v=None, box=None, verbose=True):
    """the cutter of the neutral picture or of a side picture; there the parts that are only marked compete for the pixels"""
    from .views import turns, competitors
    m = turns(oc).get(v)
    o, seeds = competitors(oc, m) if m else (None, None)
    return Cutter(oc, source(oc, v), v, box, verbose, order=o, seeds={n: l for n, l in (seeds or {}).items() if (n, v) not in oc.twins})


def hair_paint(oc, have):
    """a sample of the drawn paint of the single locks: what colours the hair of this character has"""
    from . import parts as store
    names = [n for n in oc.parts if oc[n]['role'] in ('flick', 'sidelock', 'bang', 'pigtail', 'hang') and not (oc[n].get('cut') or {}).get('under')]
    P = {n: have[n] for n in names if n in have} or store.load(oc, names)
    q = [p['img'][p['img'][..., 3] > .98][::41, :3].astype(np.float32) for p in P.values()]
    q = np.concatenate(q) if q else np.array([[.4, .2, .5]] * 50, np.float32)
    q = q / 255 if q.max() > 1.5 else q
    l = q @ np.array([.3, .59, .11], np.float32)
    ink = float(color('ink', oc) @ np.array([.3, .59, .11]))
    return q[l > ink + .3 * (np.median(l) - ink)]


def under(oc, n, c, have):
    """the plain layer below a group of locks ("under")"""
    from .parts import paste, crop
    k, v, s = oc.texels, c.get('view'), side(n)
    here = lambda q: oc.twins.get((q, v), None if v else q)
    find = lambda q: q if q in oc.at_ else f'{q}.{s}'
    names = [m for m in (here(find(q)) for q in c['under']) if m in have]
    if not names:
        return None
    a = np.array([[have[m]['ox'], have[m]['oy']] for m in names])
    b = a + [[have[m]['img'].shape[1] / k, have[m]['img'].shape[0] / k] for m in names]
    lo, hi = np.maximum(np.floor(a.min(0)) - 8, 0), np.ceil(b.max(0)) + 8
    M = paste(oc, have, (*lo, *hi), k, names)
    full = cv2.morphologyEx((M[..., 3] > .5).astype(np.uint8), cv2.MORPH_CLOSE, disc(int(1.5 * k))) > 0
    m = grow(full, -float(c.get('less', 3)) * k)
    if c.get('into'):
        q = here(find(c['into'][0]) if c['into'][0] not in oc.at_ else c['into'][0]) or c['into'][0]
        if q in have:
            f = paste(oc, have, (*lo, *hi), k, [q])[..., 3] > .5
            m = m | grow(grow(full, float(c['into'][1]) * k) & (f | full), -float(c.get('less', 3)) * k)
    m = cv2.GaussianBlur(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, disc(int(1.5 * k))).astype(np.float32), (0, 0), 1.2 * k) > .5
    if not m.any():
        return None
    good = (M[..., 3] > .95) & (line_strength(M[..., :3], k) < .2)
    rgb = cv2.GaussianBlur(push_pull(M[..., :3], good), (0, 0), 5 * k) * float(c.get('shade', .6))
    p = crop(np.dstack([rgb, cv2.GaussianBlur(m.astype(np.float32), (0, 0), .25 * k)]), lo[0], lo[1], k)
    for q in ('root', 'tip', 'soft'):
        if c.get(q) is not None:
            p[q] = c[q]
    return p


def pull(oc, only=None, box=None, verbose=True):
    """cut every part that has cut data and write it to work/parts. only: names to renew. box: area to look at (all names inside it)"""
    from . import layers, parts as store
    from .face import lash_shut, moods
    from .mouth import mouth_parts
    import os
    a = source(oc)
    C = Cutter(oc, a, None, box, verbose)
    have = store.load(oc) if os.path.exists(oc.data('parts.json')) else {}
    if box is not None and only is None:
        only = [n for n in oc.parts if C.inside(n)]
    done = {n: p for n, p in have.items() if n not in C.spec or only}
    C.label()
    deep = layers.cut(C, only, done)                                # what other parts cover, painted by a layer model
    new = {**deep, **C.all(only, {**done, **deep}, deep)}
    for n, p in {**mouth_parts(oc, C), **lash_shut(oc, C, {**have, **new}), **moods(oc, C, {**have, **new})}.items():
        if not only or n in only or base(n) in only:
            new[n] = p
    have.update(new)
    new.update(_below(oc, None, only, new, have))
    store.save(oc, new)
    views = sorted({c['view'] for c in (resolve(oc, n) for n in oc.parts) if c and c.get('view') and not c.get('skip')})
    for v in views:
        if only and not any(resolve(oc, n).get('view') == v for n in oc.parts if resolve(oc, n) and (n in only or base(n) in only)):
            continue
        mine = [c for c in (resolve(oc, n) for n in oc.parts) if c and c.get('view') == v and not c.get('skip')]
        p = [np.asarray(l, float)[:, :2] for c in mine for q in ('stroke', 'start', 'end', 'seed', 'not', 'poly', 'band', 'shape') if not isinstance(c.get(q), str) for l in many(c.get(q))]
        p += [np.asarray(l, float)[:, :2] for c in mine if c.get('trace') for q in ('shape', 'under', 'tuck') for l in many(c['trace'].get(q))]
        p = np.concatenate(p + [np.asarray(d['curve'], float)[:, :2] for c in mine if c.get('draw') for d in (c['draw'] if isinstance(c['draw'], list) else [c['draw']])])
        lo, hi = p.min(0) - 40, p.max(0) + 40
        W = cutter(oc, v, (*lo, *hi), verbose)
        f = a[..., 3][int(W.o[1] * W.k):, int(W.o[0] * W.k):][:W.H, :W.W]
        W.figure = grow(f > .5, -1.2 * W.k)
        if not hasattr(W, 'lab'):
            W.label()
        deep = layers.cut(W, only, {})
        new = {**deep, **W.all(only, deep, deep)}
        have.update(new)
        new.update(_below(oc, v, only, new, have))
        store.save(oc, new)
    return C, {n: have[n] for n in oc.parts if n in have}


def _below(oc, view, only, new, have):
    """under layers of one picture: again whenever one of their locks was cut"""
    o = {}
    for n in oc.parts:
        c = resolve(oc, n) if (oc[n].get('cut') or {}).get('under') or (oc[n].get('cut') or {}).get('twin') else None
        if not c or not c.get('under') or c.get('view') != view:
            continue
        near = {base(q) for q in c['under']}
        if not only or n in only or base(n) in only or any(base(oc[q].get('cut', {}).get('twin', q)) in near for q in new):
            p = under(oc, n, c, have)
            if p is not None:
                o[n] = have[n] = p
    return o
