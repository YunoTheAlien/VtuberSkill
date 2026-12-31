"""Side artwork: complete smooth pieces taken out of a profile drawing.

A drawing that turns past about 60 degrees shows surfaces the neutral drawing does not have (back of the head, inside of the ear seen from the
side, the full sweep of the side hair). Bending the neutral paint that far breaks its shapes, so the last part of the turn uses the paint of
the profile drawing, piece by piece: "twins" (config.py) for locks both drawings show, parts with "view" + "home" for the rest.

"cut": {"view": "090", "trace": {
    "shape": [[x, y], ...]     full outline of the piece, generous where it borders on skin or background (the drawing's own edge is taken there) and
                               exact where it borders on other hair. Several closed curves are allowed
    "under": [[x, y], ...]     where the piece goes on below something else: filled, not copied
    "tuck":  [[[x, y], ...]]   outlines of neighbours that lie over it: it goes on below them, "inset" px (2.2) inside their edge,
                               and "deep" px (8) beyond its own outline: enough for the play between them, never a copy of the whole neighbour
    "not":   [[x, y], ...]     what lies over the piece there: its paint is replaced by a filling
    "mend":  [[x, y], ...]     small places with paint that does not belong to the piece (a brow drawn through the hair): painted over
    "clean": [[x, y], ...]     the same on the finished piece: the line of a neighbour between drawn and filled paint. It would be seen as soon as
                               the neighbour moves away
    "calm":  [[x, y], ...]     a larger area that something else covered in the drawing (hair under the ear and the front locks): filled smoothly from the
                               paint around it. Fillings of several sources with hard borders between them show as patches once the cover moves
    "wipe":  [[x, y], ...]     taken away altogether: crumbs of ink beside a tip. The new edge gets a line, so give it the course the lock should have
    "ink":   [[x, y], ...]     a line of ink drawn on where something thin crosses the outline ("line": its width)
    "tip":   [[x, y], ...]     around the thin end of a lock that lies on skin: everything there that is darker than skin in red is the lock,
                               soft edges included (the labels lose the last px of a point)
    "use":   [names]           whose pixels are paint of this piece; default: all hair. "Name" stands for both sides
    "layer": "back hair"       paint for "under" and for covered pixels inside "shape" from a layer of the decomposition model (layers.py)
    "shade": 0.8               brightness of filled paint}}
Neighbours may overlap: the drawing's paint goes on across the border, so at rest nothing shows, and in motion no gap opens."""
import cv2
import numpy as np
from scipy import ndimage as nd
from .config import base

OVER = ('lash', 'lashlow', 'lashshut', 'crease', 'brow', 'white', 'iris', 'shine')      # thin things drawn over hair: the lock goes on below them


def trace(s, n, c):
    """s: labelled cutter of the side picture -> part"""
    from .cut import many, raster, smooth_curve, push_pull, grow, nearest, disc, HAIR
    from . import layers
    k, t, oc = s.k, c['trace'], s.oc
    shape, under = many(t.get('shape')), many(t.get('under'))
    hair = oc[n]['role'] in HAIR
    if t.get('use'):
        ids = [i + 1 for i, m in enumerate(s.names) if base(m) in t['use'] or m in t['use']]
    else:
        ids = [i + 1 for i, m in enumerate(s.names) if oc[m]['role'] in HAIR]
    P = np.concatenate([np.asarray(l, float)[:, :2] for l in shape + under + many(t.get('tuck')) + many(t.get('tip'))])
    lo = np.maximum(np.floor(P.min(0) - 4) - s.o, 0).astype(int)
    hi = np.minimum(np.ceil(P.max(0) + 4) - s.o, [s.W // k, s.H // k]).astype(int)
    b, off = (slice(lo[1] * k, hi[1] * k), slice(lo[0] * k, hi[0] * k)), (lo + s.o).astype(float)
    rgb, al, line, lab = s.a[b][..., :3], s.a[b][..., 3], s.line[b], s.lab[b]
    area = lambda l: raster(l, lab.shape, k, False, off) if l else np.zeros(lab.shape, np.float32)
    M, H, N, R = [area(l) for l in (shape, under, many(t.get('not')), many(t.get('mend')))]
    if t.get('tuck'):                                               # goes on below its neighbours, a little inside their outline
        T = grow(area(many(t['tuck'])) > .5, -float(t.get('inset', 2.2)) * k) & grow(M > .5, float(t.get('deep', 8.)) * k)
        T = cv2.morphologyEx((T | (M > .5)).astype(np.uint8), cv2.MORPH_CLOSE, disc(int((float(t.get('inset', 2.2)) + .8) * k))) > 0       # no slit along the shared edge
        T = cv2.morphologyEx(T.astype(np.uint8), cv2.MORPH_OPEN, disc(int(1.5 * k))) > 0
        T &= grow(area(many(t['tuck'])) > .5, .5 * k)
        H = np.maximum(H, cv2.GaussianBlur(T.astype(np.float32), (0, 0), .4 * k))
    # paint of the piece: its colour without crumbs, and the ink right beside it whoever the ink was given to
    U = (np.isin(lab, ids) | (hair & (lab == 0))) & (al > .5)          # inside the outline of a lock, paint nobody claimed is hair
    thin = np.isin(lab, [i + 1 for i, m in enumerate(s.names) if oc[m]['role'] in OVER]) if hair else np.zeros(lab.shape, bool)
    body = cv2.morphologyEx((U & (line < .3)).astype(np.uint8), cv2.MORPH_OPEN, disc(int(.35 * k))) > 0
    if hair:                                                        # deep shading inside a lock is paint of the lock, not ink
        body |= U & grow(M > .5, -1.6 * k) & ~grow(thin, .5 * k)
    q, w = nd.label(body & (M > .5))
    if w > 1:
        z = nd.sum(q > 0, q, np.arange(w + 1))
        body = body & ~((z < .01 * z.max())[q] & (q > 0))
    U = (grow(body & (M > .02), 1.9 * k) & (U | ((line > .3) & ~thin))) | (body & (M > .02))
    U = cv2.morphologyEx(U.astype(np.uint8), cv2.MORPH_CLOSE, disc(int((.9 if hair else .5) * k))) > 0
    r = U & ~grow(cv2.morphologyEx(U.astype(np.uint8), cv2.MORPH_OPEN, disc(int(1.1 * k))) > 0, .4 * k)      # stubs of foreign lines that touch the outline
    q, w = nd.label(r)
    if w:
        z = nd.mean((np.isin(lab, ids) & (line < .5)).astype(np.float32), q, np.arange(w + 1))
        U &= ~((z < .5)[q] & (q > 0))
    over = thin & ~body
    if over.any():                                                  # only where hair is on both sides of it
        over &= cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE, disc(int(4 * k))) > 0
        over = grow(cv2.morphologyEx(over.astype(np.uint8), cv2.MORPH_OPEN, disc(int(.45 * k))) > 0, .9 * k)
    U &= (N < .5) & ~over
    e = cv2.GaussianBlur(U.astype(np.float32), (0, 0), .5 * k)
    seen = np.clip(e * 1.8 - .4, 0, 1) * M
    seen = np.where(cv2.erode(al, np.ones((3, 3))) < .98, np.minimum(np.clip(e * 4, 0, 1) * M, al), seen)      # against the background the drawing's own soft edge
    F = layers.picture(s, t['layer'])[b] if t.get('layer') else None
    fill = np.maximum(H, grow(over, .8 * k) * M)
    if F is not None:                                               # the layer has its own outline; inside "shape" it also fills what others cover
        front = np.isin(lab, [i + 1 for i, m in enumerate(s.names) if oc[m]['role'] in (*HAIR, 'animalear', *OVER)]) | (hair & (lab == 0))      # skin and clothes are not in front of it
        fill = np.maximum(fill, M * cv2.GaussianBlur(grow(front & (al > .5) & ~U, .8 * k).astype(np.float32), (0, 0), .3 * k) * F[..., 3])
    fill = np.maximum(fill, 0) * (1 - np.clip(seen, 0, 1))
    good = U & (seen > .97) & (line < .22) & ~grow(~U, 1.2 * k) & (R < .5)
    if good.sum() < 50:
        good = seen > .9
    if F is not None:
        both = good & (F[..., 3] > .95)
        d = np.median((rgb - F[..., :3])[both], 0) if both.sum() > 200 else 0.
        paint = np.clip((F[..., :3] + d) * float(t.get('shade', 1.)), 0, 1)
        if (H * (F[..., 3] < .98)).any():                           # places the layer does not know either
            paint = paint * F[..., 3:] + push_pull(rgb, good) * float(t.get('shade', .75)) * (1 - F[..., 3:])
    else:
        paint = push_pull(rgb, good) * float(t.get('shade', .8 if not over.any() else 1.))
    if R.any():
        p = cv2.inpaint((rgb.clip(0, 1) * 255).astype(np.uint8), (R > .5).astype(np.uint8), int(1.5 * k), cv2.INPAINT_TELEA).astype(np.float32) / 255
        rgb = rgb + (p - rgb) * cv2.GaussianBlur((R > .5).astype(np.float32), (0, 0), .25 * k)[..., None]
    if t.get('ink'):                                                # outline drawn on where something thin crossed it
        q = np.zeros(lab.shape, np.uint8)
        for l in many(t['ink']):
            g = np.round((smooth_curve(np.asarray(l, float)[:, :2], False, .25) - off) * k * 16).astype(np.int32)
            cv2.polylines(q, [g], False, 255, max(1, round(float(t.get('line', 1.5)) * k)), cv2.LINE_AA, 4)
        q = cv2.GaussianBlur(q.astype(np.float32) / 255, (0, 0), .2 * k)[..., None] * (over | ~U | (line > .3))[..., None]
        dark = np.median(rgb[U & (line > .7)], 0) if (U & (line > .7)).any() else np.array([.08, .03, .12])
        rgb, paint = rgb + (dark - rgb) * q, paint + (dark - paint) * q
        fill = np.maximum(fill, q[..., 0] * (1 - seen))
    if t.get('tip'):
        q, red = area(many(t['tip'])), rgb[..., 0]
        skin = np.median(rgb[(q > .5) & (red > .9)], 0) if ((q > .5) & (red > .9)).sum() > 20 else np.array([.98, .85, .84])
        g = np.clip((skin[0] - .05 - red) / .3, 0, 1) * q
        g *= grow(U, 9 * k)
        rgb = np.where((g > seen)[..., None], np.clip((rgb - (1 - g[..., None]) * skin) / np.maximum(g, .25)[..., None], 0, 1), rgb)
        if (g > .95).any():                                         # a point that takes on the colour of the skin stays hair
            tone = np.median(rgb[g > .95], 0)
            z = np.clip((rgb[..., 0] - tone[0] - .12) / .2, 0, 1)[..., None] * (q > .5)[..., None]
            rgb = rgb + (tone - rgb) * z
        fill, seen = np.where(q > .5, 0, fill), np.maximum(seen, g)
    a = np.clip(seen + fill, 0, 1)
    f = np.clip(seen / np.maximum(a, 1e-3), 0, 1)[..., None]
    out = rgb * f + paint * (1 - f)
    solid = a > .9
    if solid.any():                                                 # soft edges take their colour from inside
        out = np.where((~solid)[..., None], nearest(out, solid), out)
    if t.get('calm'):
        out = calm(out, a, area(many(t['calm'])) > .5, k)
    if t.get('wipe'):
        q = np.clip(area(many(t['wipe'])), 0, 1)
        w = np.clip((float(t.get('line', 1.5)) * .8 * k - nd.distance_transform_edt(q < .5)) * .5 + .5, 0, 1) * (a > .02)      # the new edge gets its line
        dark = np.quantile(out[a > .9], .01, axis=0)
        out = out + (dark - out) * w[..., None]
        a = a * (1 - q)
        fill = np.minimum(fill, a)
    if t.get('clean'):
        q = (area(many(t['clean'])) > .5) & (a > .05)
        p = cv2.inpaint((out.clip(0, 1) * 255).astype(np.uint8), q.astype(np.uint8), int(1.5 * k), cv2.INPAINT_TELEA).astype(np.float32) / 255
        out = out + (p - out) * cv2.GaussianBlur(q.astype(np.float32), (0, 0), .25 * k)[..., None]
    return s._done(n, np.dstack([out, a, (fill > seen).astype(np.float32)]).astype(np.float32), off, c)


def calm(rgb, a, q, k, dark=1.):
    """area q filled from the paint around it, without a border; the outline stays. dark: brightness of the filling"""
    from .cut import push_pull, grow, disc
    d = nd.distance_transform_edt(a > .5)
    ink = cv2.dilate(((rgb.max(2) < .42) & (d < 2.4 * k)).astype(np.uint8), disc(int(.6 * k))) > 0
    p = cv2.GaussianBlur(push_pull(rgb, (a > .97) & ~q & (rgb.max(2) > .42) & (d > 2.6 * k)), (0, 0), 3. * k) * dark
    w = cv2.GaussianBlur((grow(q, 1.5 * k)).astype(np.float32), (0, 0), 2.2 * k)
    w = np.maximum(w, q) * (1 - cv2.GaussianBlur(ink.astype(np.float32), (0, 0), .3 * k))
    return rgb + (p - rgb) * w[..., None]


def even(img, k, size=5., share=.8, tone=None, rim=0., wide=4.):
    """painted look instead of cut bands: flat shade areas with a hard border (cel shading of a drawing or of a layer model) become soft gradients. Ink stays and
    is a wall for the gradient, thin inner lines and the outline stay as they are. size: reach in px, share: how much of the band goes,
    tone: median colour of the paint afterwards (another part's, so both read as one head of hair), rim: darker towards the ink by this
    share, fading over "wide" px, the way a painted lock is rounded"""
    a = np.asarray(img, np.float32)
    d = 255. if a[..., :4].max() > 1.5 else 1.
    rgb, al = a[..., :3] / d, a[..., 3] / d
    H, W = al.shape
    f = max(1, k // 2)                                              # work at two cells per px
    r = disc_(int(1.6 * k))
    close = np.dstack([cv2.morphologyEx(rgb[..., i], cv2.MORPH_CLOSE, r) for i in range(3)])      # paint without the thin lines on it
    ink = np.clip((.50 - rgb.max(2)) / .12, 0, 1)                   # deep shading of coloured hair keeps one strong channel, ink has none
    wall = cv2.morphologyEx((ink > .5).astype(np.uint8), cv2.MORPH_CLOSE, disc_(max(1, k // 2))) > 0
    body = (al > .9) & (ink < .3)
    s = (W // f + 1, H // f + 1)
    free = cv2.resize((body & ~wall).astype(np.float32), s, interpolation=cv2.INTER_AREA)
    free = np.where(free > .6, 1., 0.).astype(np.float32)
    v = cv2.resize(rgb * (body & ~wall)[..., None].astype(np.float32), s, interpolation=cv2.INTER_AREA) / np.maximum(cv2.resize((body & ~wall).astype(np.float32), s, interpolation=cv2.INTER_AREA), 1e-3)[..., None]
    v0 = v.copy()
    gx, gy = (free[:, 1:] * free[:, :-1])[..., None], (free[1:] * free[:-1])[..., None]
    for _ in range(int((size * k / f) ** 2 / .4)):
        dx, dy = (v[:, 1:] - v[:, :-1]) * gx * .2, (v[1:] - v[:-1]) * gy * .2
        v[:, :-1] += dx
        v[:, 1:] -= dx
        v[:-1] += dy
        v[1:] -= dy
    q = (v - v0) * free[..., None]
    w = cv2.GaussianBlur(free, (0, 0), .8)
    q = cv2.GaussianBlur(q, (0, 0), .8) / np.maximum(w, .2)[..., None]
    q = cv2.resize(q, (s[0] * f, s[1] * f), interpolation=cv2.INTER_LINEAR)[:H, :W] * (1 - ink)[..., None]
    o = rgb + np.where(q.sum(2, keepdims=True) < 0, .5, 1.) * share * q      # streaks of light keep half of their strength
    if tone is not None:
        m = body & (al > .95)
        g = np.asarray(tone, np.float32) / np.maximum(np.median(o[m], 0), 1e-3)
        o = o * (1 + (g - 1) * (1 - ink)[..., None])
    if rim:
        h, m = nd.label(ink > .5)                                   # lines only: specks of dark paint would leave blots
        h = np.concatenate([[False], nd.sum(h > 0, h, np.arange(1, m + 1)) > 12 * k * k])[h] if m else h > 0
        z = nd.distance_transform_edt(~h & (al > .5)) / k
        o = o * (1 - rim * np.exp(-(z / wide) ** 2) * (1 - ink))[..., None]
    o = np.clip(o, 0, 1)
    out = a.copy()
    out[..., :3] = o * d
    return out


def disc_(r):
    from .cut import disc
    return disc(r)
