"""The mouth of a character whose pictures only show it closed.

The closed line and the shade below it come from the picture. Everything else is drawn as complete clean shapes: two lips, inside, upper teeth,
tongue, a pout, on wish lower teeth and a tongue that is put out. All of it hangs on two lines, upper and lower lip, that the template holds for
eleven shapes: closed, eight nodes of form (-1 narrow, 0, 1 smile) x opening (0, .5, 1), and the round shapes U and O. They were traced on
frames of a finished model: a mouth gets NARROWER when it opens, only a smile stays wide. Teeth are a thin band below the upper lip (a third of
the opening looks like buck teeth), a hint of lower teeth, and the tongue fills the lower half. The inside cuts everything off, so nothing is
squashed when the mouth opens.

oc.json "mouth": {"line": [[x, y], ...] along the closed mouth from the viewer's left to right, "width": width of the drawn line,
                  "in", "deep", "tongue", "teeth", "lip": colours of the open mouth (the lip colour is read from the line),
                  "fang": "l", "r" or "lr": small pointed tooth on that side (viewer's side), "size": 1 = opening of the template,
                  "wide": widest smile as a share of the closed width (1.2), "teeth size": 1 = height of the bands of teeth, "tongue size": 1}"""
import math
import numpy as np
import cv2
from scipy.interpolate import CubicSpline

STATES = ['rest', '-1,0', '1,0', '-1,.5', '0,.5', '1,.5', '-1,1', '0,1', '1,1', 'U', 'O']   # the order of the expression keys of the mouth
ROLES = ('mouth', 'mouthin', 'tongue', 'teeth', 'lip', 'lipshade', 'mouthpout', 'tongueout')
N, RES = 25, 8                                                      # points along a lip, texels per canonical px of drawn paint


def mouth_box(oc):
    """centre and width of the closed mouth line"""
    l = np.asarray(oc.c['mouth']['line'], float)
    return [float((l[0, 0] + l[-1, 0]) / 2), float((l[0, 1] + l[-1, 1]) / 2), float(l[:, 0].max() - l[:, 0].min())]


def mouth_cut(oc, n, c):
    """the closed line is lifted off the skin, everything else is drawn by mouth_parts()"""
    if oc[n]['role'] == 'mouth':
        w = float(oc.c['mouth'].get('width', 2.)) + 2.4
        return {**{k: v for k, v in c.items() if k != 'mouth'}, 'band': [[*p[:2], w] for p in oc.c['mouth']['line']], 'lift': True, 'sign': 'dark'}
    return c


def lips(oc, T, n=N):
    """the two lip lines of every shape -> (11, 2, n, 2) in canonical px. Shape 0 lies on the own closed line, the others keep their way from it"""
    from .cut import smooth_curve
    cx, cy, w = mouth_box(oc)
    q, t = T['lips'], np.linspace(-1, 1, n)
    at, size = np.array(q['at'], float), float(oc.c['mouth'].get('size', 1.))
    o = np.zeros((len(STATES), 2, n, 2))
    for i, s in enumerate(STATES):
        for j, h in enumerate(q[s]):
            h = np.array(h, float)
            o[i, j] = CubicSpline(np.concatenate([-at[:0:-1], at]), np.concatenate([h[:0:-1] * [-1, 1], h]))(t)
    corner = o[0, :, -1].mean(0)
    x = cx + o[0].mean(0)[:, 0] / corner[0] * w / 2
    if size != 1:                                                   # a bigger or smaller opening: away from the middle line of the shape
        m = o.mean(1, keepdims=True)
        o[1:] = (m + (o - m) * size)[1:]
    k = np.minimum(1, float(oc.c['mouth'].get('wide', 1.2)) / 2 / np.abs(o[..., 0]).max((1, 2)))      # a drawn mouth is as wide as its artist wanted it: a smile adds little
    k[0] = 1
    o[..., 0] *= k[:, None, None]
    flat = o[0].mean(0)[:, 1]
    o = o * w + [cx, cy - corner[1] * w]
    own = smooth_curve(oc.c['mouth']['line'], False, .25)
    y, e = np.interp(x, own[:, 0], own[:, 1]), .012 * w
    way = y - ((flat - corner[1]) * w + cy)                         # what makes the own line special (a cat's double bow): smiles keep it, open mouths lose it
    way -= way[0] + (way[-1] - way[0]) * (t + 1) / 2
    for i, s in enumerate(STATES):
        f, g = [float(v) for v in s.split(',')] if ',' in s else (0., 1.)
        if i and f >= 0:
            o[i, 0, :, 1] += way * {0.: 1., .5: .55, 1.: .2}[g]
            o[i, 1, :, 1] += way * {0.: 1., .5: .15, 1.: 0.}[g]
    o[0, 0], o[0, 1] = np.stack([x, y - e], 1), np.stack([x, y + e], 1)
    return o


def strip(c, h, ext=0.):
    """ribbons of half height h along the lines c (shapes, n, 2) -> (shapes, 2, n, 2); ext: longer by this at both ends"""
    c = np.array(c, float)
    t = np.gradient(c, axis=1)
    t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-9)
    if ext:
        c[:, 0] -= t[:, 0] * ext
        c[:, -1] += t[:, -1] * ext
    k = np.stack([-t[..., 1], t[..., 0]], -1) * h
    return np.stack([c - k, c + k], 1)


def follow(c, pts):
    """shade and glint below the lip c (shapes, n, 2): they go up and down with its middle and get narrower with a narrow mouth, but keep
    their form (bent along an open lip a shade looks like a beard) -> (shapes, points, 2)"""
    pts, m = np.asarray(pts, float), c[:, c.shape[1] // 2]
    k = np.clip(np.ptp(c[..., 0], axis=1) / np.ptp(c[0, :, 0]), .62, 1.)
    return np.stack([m[i] + (pts - m[0]) * [k[i], 1.] for i in range(len(c))])


def soft(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def board(w, h):
    """texel grid: u from -1 to 1 along the mouth, v from 0 to 1 downward"""
    u, v = np.meshgrid((np.arange(w) + .5) / w * 2 - 1, (np.arange(h) + .5) / h)
    return u, v


def paint(rgb, a):
    return np.dstack([np.broadcast_to(np.clip(rgb, 0, 1), a.shape + (3,)), np.clip(a, 0, 1)]).astype(np.float32)


def mix(a, b, t):
    t = np.asarray(t)[..., None]
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


def colours(oc, done):
    """lip colour from the closed line of the picture, the others from oc.json or in the usual tones"""
    from .cut import color
    M, ln = oc.c['mouth'], done.get('Mouth')
    dark = np.array([.35, .05, .08])
    if ln is not None:
        a = np.asarray(ln['img'], np.float32)
        q = a[a[..., 3] > .85][:, :3]
        if len(q):
            dark = np.median(q[np.argsort(q.sum(1))[:max(1, len(q) // 3)]], 0)
    pick = lambda k, d: np.asarray(color(M[k], oc) if M.get(k) else d, float)
    dark = pick('lip', dark)
    inn = pick('in', dark * .35 + np.array([.52, .14, .17]) * .65)
    return dict(lip=dark, inn=inn, deep=pick('deep', inn * [.52, .42, .48]), tongue=pick('tongue', [.95, .50, .53]), teeth=pick('teeth', [1., .975, .965]))


def mouth_parts(oc, C):
    """all layers of the mouth: paint, mesh at rest and the places of the mesh in the ten other shapes ("ex")"""
    from .template import load
    from .cut import smooth_curve, nearest
    from .face import to_mesh
    if 'mouth' not in oc.c:
        return {}
    G, done, o, M = lips(oc, load()), C.done, {}, oc.c['mouth']
    cx, cy, w = mouth_box(oc)
    wd, col = float(M.get('width', 2.)), colours(oc, done)
    U, L = G[:, 0], G[:, 1]
    half = U[:, -1, 0] - U[:, 0, 0]                                 # width of every shape
    gap = (L - U)[:, N // 2, 1]
    s = np.linspace(-1, 1, N)
    K = lambda v: max(8, int(round(v * RES)))

    def add(n, P, img, res=RES, drawn=True):
        """P: (shapes, rows, columns, 2)"""
        P = np.asarray(P, float)
        r = P[0].reshape(-1, 2)
        ex = (P[1:] - P[:1]).reshape(len(STATES) - 1, -1, 2).transpose(1, 0, 2)
        o[n] = dict(ox=float(r[:, 0].min()), oy=float(r[:, 1].min()), img=img, res=res, V=[P.shape[2], P.shape[1]], rest=r.round(4).tolist(), ex=ex.round(4).tolist(), drawn=drawn)

    for n in oc.parts:
        role = oc[n]['role']
        if role not in ROLES:
            continue
        if role == 'mouth':                                         # the drawn line, straightened; it goes on its own middle line
            if n not in done:
                continue
            l = smooth_curve(M['line'], False, .2)
            h, e = (wd + 2.4) / 2, .8
            P = strip((U + L) / 2, h, e)
            img = to_mesh(done[n], P[0].reshape(-1, 2), (N, 2), (K(2 * h), K(w + 2 * e)))
            add(n, P, img, drawn=False)
        elif role == 'lipshade':                                    # shade and glint below the lip keep their place under it
            if n not in done:
                continue
            p = done[n]
            a = np.asarray(p['img'], np.float32).copy()
            r = p.get('res', oc.texels)
            y, x = np.nonzero(a[..., 3] > .02)
            if not len(x):
                continue
            b = [p['ox'] + x.min() / r - .5, p['oy'] + y.min() / r - .5, p['ox'] + (x.max() + 1) / r + .5, p['oy'] + (y.max() + 1) / r + .5]
            rest = np.stack(np.meshgrid(np.linspace(b[0], b[2], 11), np.linspace(b[1], b[3], 4)), -1).reshape(-1, 2)
            img = to_mesh(p, rest, (11, 4), (K(b[3] - b[1]), K(b[2] - b[0])))
            h_, w_ = img.shape[:2]                                   # the paint ends softly inside its mesh
            f = np.minimum(np.minimum(np.arange(w_) + .5, w_ - .5 - np.arange(w_))[None], np.minimum(np.arange(h_) + .5, h_ - .5 - np.arange(h_))[:, None])
            img[..., 3] *= soft(f / (1.2 * RES))
            add(n, follow(L, rest).reshape(len(STATES), 4, 11, 2), img, drawn=False)
        elif role == 'mouthin':
            rows = 6
            v = np.linspace(0, 1, rows)[None, :, None, None]
            u, y = board(192, 128)
            t = (1 - soft((np.abs(y - .32) - .10) / .20)) * (1 - soft((np.abs(u) - .45) / .3))      # the throat: a darker band under the upper teeth
            add(n, U[:, None] * (1 - v) + L[:, None] * v, paint(mix(col['inn'], col['deep'], t), np.ones_like(y)))
        elif role == 'teeth':
            low = 'low' in n.lower()
            z = float(M.get('teeth size', 1.))
            f = np.minimum((.13 if low else .19) * gap, (.045 if low else .072) * w) * z  # height in the middle; full size once the mouth is well open
            f[0], f[9:] = .012 * w, f[9:] * .8
            prof = np.clip(1 - np.abs(s / (.86 if low else .93)) ** (2.6 if low else 3.2), .02, 1) ** .8
            d = np.stack([np.zeros((len(f), N)), f[:, None] * prof, 2 * f[:, None] * prof], 1)
            H = (L if low else U)[:, None].repeat(3, 1)
            H[..., 1] += -d[:, ::-1] if low else d
            u, y = board(384, 96)
            y = 1 - y if low else y
            edge = .5
            for q in str(M.get('fang', '')) if not low else '':
                x0 = -.46 if q == 'l' else .46
                edge = np.maximum(edge, .5 + .42 * np.clip(1 - np.abs(u - x0) / .055, 0, 1) ** .8)
            a = np.clip((edge - y) * 96 / 1.6 + .5, 0, 1)
            shade = 1 - (.26 if low else .16) * (1 - soft(y / .34)) - .10 * np.abs(u) ** 4
            add(n, H, paint(col['teeth'] * np.stack([shade ** .8, shade, shade], -1), a))
        elif role == 'tongue':
            z = np.clip(gap / gap[:9].max(), 0, 1)                  # a low hill behind the lower teeth, dark all round it: about half of the opening in width and height, a little more when wide open
            z, m = z * z * (3 - 2 * z), float(M.get('tongue size', 1.))
            a_ = np.minimum(.21 * w, (.25 + .09 * z) * half) * m
            top, bot = L[:, N // 2, 1] - (.46 + .12 * z) * gap * m, L[:, N // 2, 1] - .04 * gap
            c = (U[:, N // 2, 0] + L[:, N // 2, 0]) / 2
            g, v = np.linspace(-1, 1, 9), np.linspace(0, 1, 5)
            P = np.stack([np.stack([c[i] + a_[i] * np.broadcast_to(g, (5, 9)), top[i] + (bot[i] - top[i]) * np.broadcast_to(v[:, None], (5, 9))], -1) for i in range(len(STATES))])
            r = P[0]
            r[..., 1] = np.interp(r[..., 0], U[0, :, 0], (U[0, :, 1] + L[0, :, 1]) / 2) + (v[:, None] - .5) * .024 * w      # closed: flat between the lips
            u, y = board(224, 160)
            dent = .13 * np.exp(-(u / .20) ** 2)                    # two soft lobes with a groove between them
            y0, y1 = .03 + dent, .97 - .10 * np.abs(u) ** 2
            yy = (y - (y0 + y1) / 2) / ((y1 - y0) / 2)
            rim = (np.abs(u) / .97) ** 2.6 + np.abs(yy) ** 2.4
            a = np.clip((1 - rim) * 16 + .5, 0, 1)
            t = .42 * soft((rim - .55) / .45) * soft((yy + 1.1) / .8)
            groove = np.exp(-(u / .055) ** 2) * soft((y - .10) / .12) * (1 - soft((y - .62) / .3)) * .45
            rgb = mix(col['tongue'], col['tongue'] * [.80, .58, .62], np.clip(t + groove, 0, 1))
            glint = np.exp(-(((u + .42) / .13) ** 2 + ((y - .40) / .09) ** 2)) * .55
            add(n, P, paint(mix(rgb, [1, .93, .92], glint), a))
        elif role == 'lip':
            low = 'low' in n.lower()
            h, e = 1.1 * wd, .35 * wd
            P = strip(L if low else U, h, e)
            u, y = board(480, 48)
            t = (.40 + .22 * np.abs(u) ** 3 if low else .62 - .06 * np.abs(u) ** 4) * wd      # thinner than the closed line: an open mouth is held by its dark inside
            ln = half.max() / 2 + e
            t = t * np.sqrt(np.clip((1 - np.abs(u)) * ln / (.55 * wd), 0, 1))                # round ends
            a = np.clip((t / 2 - np.abs(y - .5) * 2 * h) * 48 / (2 * h) / 1.4 + .5, 0, 1) * (t > .02)
            add(n, P, paint(mix(col['lip'], col['lip'] * .55 + col['inn'] * .45, .5 * (1 - np.abs(u) ** 2)) if low else col['lip'], a))
        elif role == 'mouthpout':                                   # the line pushed up in the middle with a short shade of the lower lip
            c, up, dn = (U + L) / 2, .10 * w, .30 * w
            v = np.linspace(-up, dn, 5)
            c = strip(c, 0., .03 * w)[:, 0]
            P = np.stack([c + [0, q] for q in v], 1)
            u, y = board(480, 160)
            d = -up + y * (up + dn)
            sq = half[1] / 2 + .03 * w                              # drawn for the narrow shape: this is where it is seen
            t = wd * 1.12 * np.sqrt(np.clip((1 - np.abs(u)) * sq / (.6 * wd), 0, 1))
            px = 160 / (up + dn)
            line = np.clip((t / 2 - np.abs(d)) * px / 1.4 + .5, 0, 1) * (t > .02)
            t2 = .75 * wd * np.sqrt(np.clip(1 - (u / .42) ** 2, 0, 1))
            low = np.clip((t2 / 2 - np.abs(d - .165 * w + .02 * w * (u / .42) ** 2)) * px / 2.4 + .5, 0, 1) * (t2 > .02) * .6
            a = np.maximum(line, low)
            add(n, P, paint(mix(col['lip'], col['lip'] * .5 + np.array([.93, .55, .55]) * .5, (low > line) * 1.), a))
        elif role == 'tongueout':                                   # put out over the lower lip: a short half oval that starts inside the opening
            z = M.get('tongue out', [.40, .21])                     # its width at the lip and how far it hangs over it, shares of the mouth width
            wide = .5 * z[0] * w * np.clip(half / w, .72, 1.08)     # a narrow mouth has a narrow tongue
            out, inside = z[1] * w, .72 * gap + .02 * w
            c, e = L[:, N // 2], 1.22                               # room for the outline beside the paint
            g, v = np.linspace(-1, 1, 9), np.linspace(0, 1, 7)
            y0, y1 = c[:, 1] - inside, c[:, 1] + out * 1.12
            P = np.stack([np.stack([c[i, 0] + e * wide[i] * np.broadcast_to(g, (7, 9)), y0[i] + (y1[i] - y0[i]) * np.broadcast_to(v[:, None], (7, 9))], -1) for i in range(len(STATES))])
            u, y = board(224, 200)
            q = 4                                                   # drawn for the smiling half open mouth, where it is seen
            H = (y1 - y0)[q]
            X, Y = u * e * wide[q], y * H - inside[q]               # px from the middle of the lower lip
            tip = np.clip(Y / out, 0, 1)
            side = wide[q] * (1 - .10 * soft((Y + inside[q]) / (inside[q] + .5 * out))) * np.sqrt(np.clip(1 - tip ** 2.5, 0, 1))
            m = (np.abs(X) < side) & (Y < out)
            px = 200 / H
            import cv2
            sx = 224 / (2 * e * wide[q])
            f = max(sx, px)
            big = cv2.resize(m.astype(np.float32), (int(round(224 * f / sx)), int(round(200 * f / px))), interpolation=cv2.INTER_LINEAR) > .5
            d = np.pad(big, 1).astype(np.uint8)
            d = (cv2.distanceTransform(d, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - d, cv2.DIST_L2, 5))[1:-1, 1:-1] / f
            d = cv2.GaussianBlur(cv2.resize(d.astype(np.float32), (224, 200), interpolation=cv2.INTER_AREA), (0, 0), 1.)
            ln = .50 * wd                                           # as thin as the lower lip
            fill, line = np.clip(d * f / 1.4 + .5, 0, 1), np.clip((d + ln) * f / 1.4 + .5, 0, 1)
            top = soft(y / .10)
            un, yn = X / wide[q], Y / out
            groove = np.exp(-(un / .07) ** 2) * soft((yn + .9) / .5) * (1 - soft((yn - .25) / .4)) * .40
            t = .50 * (1 - soft(d / (.055 * w))) + groove + .60 * (1 - soft((yn + 1.) / .9))        # darker rim, groove, shade of the upper lip
            rgb = mix(col['tongue'], col['tongue'] * [.80, .58, .62], np.clip(t, 0, 1))
            rgb = mix(rgb, [1, .93, .92], np.exp(-(((un + .42) / .16) ** 2 + ((yn - .42) / .15) ** 2)) * .6)
            add(n, P, paint(mix(np.broadcast_to(col['lip'], rgb.shape), rgb, fill), line * top))
    return o


def even_lips(up, low, at=(0, .2, .4, .6, .8, .9, 1.)):
    """lip lines measured on a finished rig (shapes, points, 2), made even on both sides and smooth: half curves from the middle to the corner"""
    o, at = dict(at=list(at)), np.array(at, float)
    for k, name in enumerate(STATES):
        s = np.linspace(-1, 1, up.shape[1])
        c, half = np.mean([q[k, i, 0] for q in (up, low) for i in (0, -1)]), []
        for q in (up[k], low[k]):
            x = q[:, 0] - c
            half.append(((x - x[::-1]) / 2, (q[:, 1] + q[::-1, 1]) / 2))
        cx, cy = np.mean([h[0][-1] for h in half]), np.mean([h[1][-1] for h in half])       # both lips end in one point
        A, B = lambda t: np.stack([t - t ** 5, t ** 3 - t ** 5], 1), lambda t: np.stack([1 - t ** 6, t ** 2 - t ** 6, t ** 4 - t ** 6], 1)
        o[name] = []
        for x, y in half:
            a = np.linalg.lstsq(A(s), x - cx * s ** 5, rcond=None)[0]
            b = np.linalg.lstsq(B(s)[1:-1], (y - cy * s ** 6)[1:-1], rcond=None)[0]
            o[name].append(np.stack([A(at) @ a + cx * at ** 5, B(at) @ b + cy * at ** 6], 1).round(4).tolist())
    return o
